//! M-FARM-1..4. A seeded, shrinkable state machine across two logical
//! sessions, their home lanes and three workers. The model knows membership,
//! frame ownership and expected pixels, not the broker's queue or heuristics.
//!
//! The real home handles pairing, offers, byte authorization, scheduling,
//! PNG validation, receipt persistence and status. We replace QUIC delivery
//! order and the clock, not the broker. A separate trace also kills a real
//! Rust renderer between acceptance and return of a leased frame.
#[path = "support/farm_fixture.rs"]
mod farm_fixture;

use ba_farm::{
    Hash, Id, Unit,
    broker::{Event, RunHandle},
    home::testing::{Driver, Envelope, Participant},
    leases::{LEASE_TTL, Owner},
    scheduler::MAX_ATTEMPTS,
    sha256,
};
use ba_imaging::{PngChannels, encode_png_rgba8};
use farm_fixture::{COHORT, GENERATION, address, broker, peer, sequence};
use serde_json::Value;
use std::{
    array,
    future::Future,
    io::{BufRead, BufReader, Read, Write},
    pin::pin,
    process::{Command, Stdio},
    task::{Context, Poll, Waker},
    time::Duration,
};
use tear_pbt::prelude::*;

const WORKERS: usize = 3;
const JOBS: usize = 2;
const HOME: usize = WORKERS;

fn generation(job: usize) -> Id {
    let mut id = GENERATION;
    id[0] += job as u8;
    id
}

#[derive(Clone, Copy, Debug)]
enum Lane {
    Worker(usize),
    Home(usize),
}

#[derive(Clone, Copy, Debug)]
enum Step {
    Host(usize, usize),
    Join(usize),
    Revoke(usize),
    SubmitSequence(usize, u8),
    LeaseClaim(Lane),
    LeaseComplete(Lane),
    WorkerCrash(usize),
    Disconnect(usize),
    Reconnect(usize),
    LocalPriorityYield(usize),
    Resume(usize),
    JobCancel(usize),
    CorruptFrameInjection(usize),
    Replay(usize),
}

fn step() -> Gen<Step> {
    use Lane::*;
    use Step::*;
    r#gen::tuple((
        r#gen::u8_range(0..=20),
        r#gen::usize_range(0..=WORKERS - 1),
        r#gen::usize_range(0..=JOBS - 1),
        r#gen::u8_range(0..=u8::MAX),
    ))
    .map(|(kind, w, job, tag)| match kind {
        0 | 1 => Host(w, job),
        2 => Join(w),
        3 => Revoke(w),
        4 | 5 => SubmitSequence(job, tag),
        6..=8 => LeaseClaim(Worker(w)),
        9 | 10 => LeaseComplete(Worker(w)),
        11 => LeaseClaim(Home(job)),
        12 => LeaseComplete(Home(job)),
        13 => WorkerCrash(w),
        14 => Disconnect(w),
        15 => Reconnect(w),
        16 => LocalPriorityYield(w),
        17 => Resume(w),
        18 => JobCancel(job),
        19 => CorruptFrameInjection(w),
        _ => Replay(w),
    })
}

// --- Reference: a set of grants and a table of frame states, no scheduler. ---

#[derive(Default)]
struct Membership {
    invited: Option<usize>,
    granted: [bool; JOBS],
    online: bool,
    yielded: bool,
}

#[derive(Default)]
struct Frame {
    holder: Option<usize>,
    attempts: u8,
    winner: Option<(usize, Hash)>,
}

struct ModelJob {
    label: String,
    scene: Vec<u8>,
    frames: Vec<i32>,
    ledger: Vec<Frame>,
    input: usize,
}

impl ModelJob {
    fn done(&self) -> usize {
        self.ledger.iter().filter(|f| f.winner.is_some()).count()
    }

    fn pending(&self) -> bool {
        self.ledger
            .iter()
            .any(|f| f.holder.is_none() && f.winner.is_none())
    }

    fn held(&self, lane: usize) -> Option<usize> {
        self.ledger.iter().position(|f| f.holder == Some(lane))
    }

    fn claim(&mut self, lane: usize, unit: Unit) {
        assert!(self.held(lane).is_none(), "M-FARM-2: lane already occupied");
        let n = unit.ordinal as usize;
        assert_eq!(unit.frame, self.frames[n]);
        assert_eq!(unit.recipe_index, 0);
        let f = &mut self.ledger[n];
        assert!(
            f.holder.is_none() && f.winner.is_none(),
            "M-FARM-2: duplicate grant"
        );
        f.attempts += 1;
        assert!(f.attempts <= MAX_ATTEMPTS);
        f.holder = Some(lane);
    }

    fn verify(&mut self, lane: usize, event: Event) {
        let Event::Verified {
            unit, png, done, ..
        } = event
        else {
            panic!("M-FARM-2: missing verified event");
        };
        let n = self
            .held(lane)
            .expect("M-FARM-2: completion without a holder");
        assert_eq!(unit.ordinal as usize, n);
        assert_eq!(unit.frame, self.frames[n]);
        assert_eq!(done as usize, self.done() + 1);
        let image = image::load_from_memory(&png).unwrap().to_rgba8();
        assert_eq!(image.dimensions(), (8, 8));
        // The oracle uses the submitted bytes and requested ordinal. The
        // renderer used only the delivered scene and its issued unit.
        assert_eq!(
            image.as_raw(),
            &pixels(&self.scene, n as u32, self.frames[n])
        );
        let f = &mut self.ledger[n];
        assert_eq!(f.holder.take(), Some(lane));
        assert!(
            f.winner.replace((lane, sha256(&png))).is_none(),
            "M-FARM-2: double commit"
        );
    }

    fn check_status(&self, status: &Value) {
        assert_eq!(status["total"], self.frames.len());
        assert_eq!(status["verified"], self.done());
        assert_eq!(
            status["in_flight"],
            self.ledger.iter().filter(|f| f.holder.is_some()).count()
        );
        let retries: usize = self
            .ledger
            .iter()
            .map(|f| f.attempts.saturating_sub(1) as usize)
            .sum();
        assert_eq!(status["retries"], retries);
        assert_eq!(status["input_bytes_sent"], self.input);
        assert_eq!(
            status["home_frames"],
            self.ledger
                .iter()
                .filter(|f| matches!(f.winner, Some((HOME, _))))
                .count()
        );
        if let Some(receipts) = status["provenance"].as_array() {
            // Only the most recent run has the bounded provenance projection.
            assert_eq!(receipts.len(), self.done());
            let mut seen = std::collections::BTreeSet::new();
            for row in receipts {
                let frame = row["frame"].as_i64().unwrap() as i32;
                assert!(seen.insert(frame), "M-FARM-2: duplicate receipt");
                let n = self.frames.iter().position(|f| *f == frame).unwrap();
                let (_, digest) = self.ledger[n].winner.expect("receipt for unfinished frame");
                let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
                assert_eq!(row["sha256"], hex);
            }
        }
    }
}

#[derive(Default)]
struct Model {
    members: [Membership; WORKERS],
    jobs: [Option<ModelJob>; JOBS],
}

impl Model {
    fn busy(&self, w: usize) -> bool {
        self.jobs.iter().flatten().any(|j| j.held(w).is_some())
    }

    fn eligible(&self, w: usize, j: usize) -> bool {
        let m = &self.members[w];
        m.granted[j] && m.online && !m.yielded && !self.busy(w)
    }
}

// --- Driver: only observed tickets, attempts, scene bytes and handles. ---

fn pixels(scene: &[u8], ordinal: u32, frame: i32) -> Vec<u8> {
    // Carry the whole scene fingerprint as well as the exact frame and
    // ordinal. A reordered frame cannot accidentally have the same pixels.
    let hash = sha256(scene);
    let identity = [ordinal.to_le_bytes(), frame.to_le_bytes()].concat();
    (0..64)
        .flat_map(|i| [hash[i % 32], identity[i % 8], i as u8, 255])
        .collect()
}

fn render(scene: &[u8], unit: Unit) -> Vec<u8> {
    encode_png_rgba8(
        8,
        8,
        &pixels(scene, unit.ordinal, unit.frame),
        PngChannels::Rgba,
    )
    .unwrap()
}

/// All state transitions have explicit delivery barriers. A missing expected
/// event fails at that step rather than waiting for a scheduler timeout.
fn next(run: &mut RunHandle) -> anyhow::Result<Event> {
    let mut event = pin!(run.next());
    match event.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(result) => result,
        Poll::Pending => panic!("M-FARM-4: no event at the transition boundary"),
    }
}

struct Claim {
    job: usize,
    envelope: Envelope,
    attempt: Id,
    unit: Unit,
    received: Vec<u8>,
}

struct Client {
    lane: Participant,
    ticket: Option<String>,
    active: Option<Claim>,
    late: Option<Claim>,
}

struct Live {
    handle: RunHandle,
    local: Option<(Id, Unit)>,
}

struct Trial {
    model: Model,
    driver: Driver,
    clients: [Client; WORKERS],
    runs: [Option<Live>; JOBS],
    serial: u32,
    _root: tempfile::TempDir,
}

impl Trial {
    fn new() -> Self {
        let root = tempfile::tempdir().unwrap();
        Self {
            model: Model::default(),
            driver: broker(root.path()),
            clients: array::from_fn(|i| Client {
                lane: peer(i as u8, COHORT),
                ticket: None,
                active: None,
                late: None,
            }),
            runs: array::from_fn(|_| None),
            serial: 0,
            _root: root,
        }
    }

    fn host(&mut self, w: usize, j: usize) {
        let home = &self.driver.home;
        let peer = &mut self.clients[w];
        let invitation = home
            .host(peer.lane.id, generation(j), address(home.id()))
            .unwrap();
        let m = &mut self.model.members[w];
        if m.granted.contains(&true) {
            assert!(invitation.is_none());
            m.granted[j] = true;
        } else {
            m.invited = Some(j);
            peer.ticket = Some(invitation.unwrap().encode());
        }
    }

    async fn connect(&mut self, w: usize, join: bool) {
        let ticket = join.then(|| self.clients[w].ticket.take()).flatten();
        let m = &mut self.model.members[w];
        let invited = if join { m.invited.take() } else { None };
        assert_eq!(ticket.is_some(), invited.is_some());
        let expected = invited.is_some() || m.granted.contains(&true);
        let before = self.clients[w].lane;
        let result = self
            .driver
            .connect(&mut self.clients[w].lane, ticket.as_deref());
        if !expected {
            assert!(result.is_err(), "M-FARM-1: unpaired resume");
            return;
        }
        assert!(result.unwrap());
        assert_ne!(self.clients[w].lane.owner, before.owner);
        if let Some(j) = invited {
            m.granted[j] = true;
        }
        m.online = true;
        m.yielded = false;
        self.fence(w, true).await;
        // A delayed EOF from the previous connection must not evict the new one.
        self.driver.disconnect(before);
    }

    fn submit(&mut self, j: usize, tag: u8) {
        if self.runs[j].is_some() {
            return;
        }
        self.serial += 1;
        let label = format!("job-{}-{}", j + 1, self.serial);
        let frames: Vec<_> = (0..(7 + i32::from(tag % 4)))
            .map(|n| i32::from(tag) - 96 + n * (1 + i32::from(tag % 3)))
            .collect();
        let scene = [
            b"BLENDER".as_slice(),
            &self.serial.to_le_bytes(),
            &[tag, j as u8],
        ]
        .concat();
        let mut spec = sequence(frames.clone());
        spec.job = Some(label.clone());
        spec.session = format!("shot-{j}");
        let dispatched = (0..WORKERS).any(|w| self.model.eligible(w, j));
        let run = self
            .driver
            .home
            .start(spec, generation(j), scene.clone())
            .unwrap();
        assert_eq!(run.is_some(), dispatched, "M-FARM-1: admission diverged");
        let Some(handle) = run else { return }; // ordinary local path, never a farm lease
        self.model.jobs[j] = Some(ModelJob {
            label,
            scene,
            ledger: (0..frames.len()).map(|_| Frame::default()).collect(),
            frames,
            input: 0,
        });
        self.runs[j] = Some(Live {
            handle,
            local: None,
        });
        self.local_claim(j); // opening the run reserves ordinal zero for home
    }

    fn local_claim(&mut self, j: usize) {
        let Some(job) = &mut self.model.jobs[j] else {
            return;
        };
        if job.held(HOME).is_some() || !job.pending() {
            return;
        }
        let live = self.runs[j].as_mut().unwrap();
        let Event::Render { attempt, unit } = next(&mut live.handle).unwrap() else {
            panic!("M-FARM-4: home cannot make progress");
        };
        job.claim(HOME, unit);
        assert!(live.local.replace((attempt, unit)).is_none());
    }

    fn claim(&mut self, w: usize) {
        let peer = &self.clients[w];
        let offer = self.driver.offer(peer.lane);
        if !self.model.members[w].online {
            assert!(offer.is_err(), "M-FARM-1: disconnected worker got an offer");
            return;
        }
        let Some(envelope) = offer.unwrap() else {
            return;
        }; // estimator can keep small tails local
        let j = self
            .runs
            .iter()
            .position(|r| r.as_ref().is_some_and(|r| r.handle.id() == envelope.run()))
            .unwrap();
        assert!(
            self.model.eligible(w, j),
            "M-FARM-1: offered ungranted, busy or yielded work"
        );
        let job = self.model.jobs[j].as_mut().unwrap();
        assert!(job.pending());
        let received = self.driver.fetch(&envelope).unwrap();
        assert_eq!(
            received, job.scene,
            "M-FARM-1: scene crossed session boundary"
        );
        job.input += received.len() + envelope.descriptor_len();
        let lease = self
            .driver
            .take(&envelope)
            .unwrap()
            .expect("fresh offer has work");
        assert_eq!(lease.owner, peer.lane.owner);
        let [unit] = lease.units[..] else {
            panic!("one physical frame per lease")
        };
        job.claim(w, unit);
        assert!(
            self.clients[w]
                .active
                .replace(Claim {
                    job: j,
                    envelope,
                    attempt: lease.attempt,
                    unit,
                    received
                })
                .is_none()
        );
    }

    async fn complete(&mut self, lane: Lane) {
        let (j, who) = match lane {
            Lane::Worker(w) => {
                let Some(c) = self.clients[w].active.take() else {
                    return;
                };
                let png = render(&c.received, c.unit);
                let digest = self
                    .driver
                    .deliver(&c.envelope, c.attempt, c.unit, png.clone())
                    .await
                    .unwrap();
                assert_eq!(digest, sha256(&png));
                self.driver.credit(self.clients[w].lane, true).unwrap();
                let j = c.job;
                self.clients[w].late = Some(c);
                self.replay(w).await;
                (j, w)
            }
            Lane::Home(j) => {
                let Some(live) = &mut self.runs[j] else {
                    return;
                };
                let Some((attempt, unit)) = live.local.take() else {
                    return;
                };
                let png = render(&self.model.jobs[j].as_ref().unwrap().scene, unit);
                live.handle
                    .rendered(attempt, unit, png, 1000)
                    .await
                    .unwrap();
                (j, HOME)
            }
        };
        let job = self.model.jobs[j].as_mut().unwrap();
        let live = self.runs[j].as_mut().unwrap();
        job.verify(who, next(&mut live.handle).unwrap());
        if job.done() == job.frames.len() {
            assert!(matches!(next(&mut live.handle).unwrap(), Event::Complete));
            self.terminal(j, "complete");
        }
    }

    async fn replay(&self, w: usize) {
        if let Some(c) = &self.clients[w].late {
            let png = render(&c.received, c.unit);
            assert!(
                self.driver
                    .deliver(&c.envelope, c.attempt, c.unit, png)
                    .await
                    .is_err(),
                "M-FARM-2: stale or duplicate receipt accepted"
            );
        }
    }

    async fn fence(&mut self, w: usize, closed: bool) {
        if let Some(c) = self.clients[w].active.take() {
            let job = self.model.jobs[c.job].as_mut().unwrap();
            assert_eq!(job.ledger[c.unit.ordinal as usize].holder.take(), Some(w));
            self.clients[w].late = Some(c);
        }
        if closed && let Some(old) = &self.clients[w].late {
            assert!(
                self.driver.fetch(&old.envelope).is_err(),
                "M-FARM-1: stale fetch disclosed bytes"
            );
            assert!(
                !matches!(self.driver.take(&old.envelope), Ok(Some(_))),
                "M-FARM-3: stale lease"
            );
        }
        self.replay(w).await;
    }

    async fn disconnect(&mut self, w: usize) {
        self.driver.disconnect(self.clients[w].lane);
        self.model.members[w].online = false;
        self.model.members[w].yielded = false;
        self.fence(w, true).await;
    }

    /// Unlike a clean disconnect, a dead process can go silent without
    /// delivering EOF. Keep every survivor alive across one logical TTL.
    async fn crash(&mut self, w: usize) {
        if let Some(lost) = &self.clients[w].active {
            for _ in 0..2 {
                for live in self.runs.iter().flatten() {
                    if let Some((attempt, _)) = live.local {
                        assert!(live.handle.renew(attempt));
                    }
                }
                for (i, peer) in self.clients.iter().enumerate() {
                    if i != w
                        && let Some(c) = &peer.active
                    {
                        self.driver.heartbeat(&c.envelope, c.attempt).unwrap();
                    }
                }
                self.driver.advance(LEASE_TTL / 2);
            }
            for (j, live) in self.runs.iter().enumerate() {
                let Some(live) = live else { continue };
                let expired = self.driver.expire(live.handle.id()).unwrap();
                if lost.job == j {
                    assert_eq!(
                        expired,
                        [self.clients[w].lane.owner],
                        "M-FARM-3: lost lease"
                    );
                } else {
                    assert!(expired.is_empty(), "M-FARM-3: unrelated run lost credit");
                }
            }
            assert!(self.driver.heartbeat(&lost.envelope, lost.attempt).is_err());
        }
        self.disconnect(w).await;
    }

    async fn corrupt(&mut self, w: usize) {
        if let Some(c) = &self.clients[w].active {
            let mut bad = render(&c.received, c.unit);
            *bad.last_mut().unwrap() ^= 1; // invalid IEND CRC even with a fresh transport hash
            assert!(
                self.driver
                    .deliver(&c.envelope, c.attempt, c.unit, bad)
                    .await
                    .is_err(),
                "M-FARM-2: corrupt but correctly hashed PNG won"
            );
            self.disconnect(w).await; // same fence as an aborted result conversation
        }
    }

    async fn cancel(&mut self, j: usize) {
        let Some(live) = &mut self.runs[j] else {
            return;
        };
        live.handle.cancel();
        assert!(
            next(&mut live.handle).is_err(),
            "M-FARM-3: cancelled run advanced"
        );
        let job = self.model.jobs[j].as_mut().unwrap();
        for frame in &mut job.ledger {
            frame.holder = None;
        }
        let snapshot = self.driver.home.snapshot();
        let row = job_status(&snapshot, &job.label);
        job.check_status(row);
        assert_eq!(row["stage"], "cancelled");
        let id = live.handle.id();
        assert!(self.driver.held(id, Owner::HOME).unwrap().is_empty());
        for w in 0..WORKERS {
            if self.clients[w].active.as_ref().is_some_and(|c| c.job == j) {
                let claim = self.clients[w].active.take().unwrap();
                // Check the cancellation fence *before* the stream closes.
                assert!(
                    self.driver
                        .held(id, self.clients[w].lane.owner)
                        .unwrap()
                        .is_empty()
                );
                assert!(self.driver.fetch(&claim.envelope).is_err());
                self.clients[w].late = Some(claim);
                self.replay(w).await;
                self.disconnect(w).await;
            }
        }
        self.terminal(j, "cancelled");
    }

    fn terminal(&mut self, j: usize, stage: &str) {
        drop(self.runs[j].take().unwrap());
        let job = self.model.jobs[j].take().unwrap();
        let status = self.driver.home.snapshot();
        let row = job_status(&status, &job.label);
        job.check_status(row);
        assert_eq!(row["stage"], stage);
        assert_eq!(row["in_flight"], 0);
        assert_eq!(job.done() == job.frames.len(), stage == "complete");
    }

    fn audit(&self) {
        let telemetry = self.driver.home.telemetry();
        let status = self.driver.home.snapshot();
        for (j, model) in self.model.jobs.iter().enumerate() {
            assert_eq!(
                self.driver.home.ready(generation(j), COHORT.device),
                (0..WORKERS).any(|w| self.model.eligible(w, j)),
                "M-FARM-1: wrong credits"
            );
            let Some(job) = model else { continue };
            let run = self.runs[j].as_ref().unwrap().handle.id();
            let row = job_status(&status, &job.label);
            job.check_status(row);
            assert_eq!(row["stage"], "render");
            let live = telemetry
                .jobs
                .iter()
                .find(|run| run.session == format!("shot-{j}") && run.stage == "render")
                .unwrap();
            assert_eq!(live.frames.len(), job.frames.len());
            for (n, f) in live.frames.iter().enumerate() {
                let model = &job.ledger[n];
                assert_eq!(f.number, job.frames[n]);
                let expected = if model.winner.is_some() {
                    2
                } else if model.holder.is_some() {
                    1
                } else if model.attempts > 0 {
                    3
                } else {
                    0
                };
                assert_eq!(f.state, expected);
                assert_eq!(
                    f.owner,
                    model
                        .winner
                        .map(|(w, _)| w)
                        .or(model.holder)
                        .map(|w| if w == HOME {
                            [0; 32]
                        } else {
                            *self.clients[w].lane.id.as_bytes()
                        })
                );
            }
            for lane in 0..=HOME {
                let owner = if lane == HOME {
                    Owner::HOME
                } else {
                    self.clients[lane].lane.owner
                };
                let held = self.driver.held(run, owner).unwrap();
                let expected: Vec<_> = job.held(lane).into_iter().map(|n| n as u32).collect();
                assert_eq!(held, expected, "M-FARM-3: orphaned or missing lease");
            }
        }
        for (w, peer) in self.clients.iter().enumerate() {
            let m = &self.model.members[w];
            let id = peer.lane.id.to_string();
            let row = status["workers"]
                .as_array()
                .unwrap()
                .iter()
                .find(|p| p["id"] == id);
            assert_eq!(row.is_some(), m.granted.contains(&true));
            let expected = if !m.online {
                "offline"
            } else if m.yielded {
                "yielded"
            } else if self.model.busy(w) {
                "rendering"
            } else {
                "idle"
            };
            if let Some(row) = row {
                assert_eq!(row["state"], expected);
            }
            if !m.online {
                assert!(
                    self.driver.offer(peer.lane).is_err(),
                    "M-FARM-1: unpaired lane authorized"
                );
            }
        }
    }

    async fn apply(&mut self, op: Step) {
        use Step::*;
        self.driver.advance(Duration::from_millis(1));
        match op {
            Host(w, j) => self.host(w, j),
            Join(w) => self.connect(w, true).await,
            Reconnect(w) => self.connect(w, false).await,
            Revoke(w) => {
                let m = &mut self.model.members[w];
                let id = self.clients[w].lane.id;
                let known = m.invited.is_some() || m.granted.contains(&true);
                assert_eq!(self.driver.home.revoke(&id.to_string()).unwrap(), known);
                *m = Membership::default();
                self.clients[w].ticket = None;
                self.fence(w, true).await;
            }
            SubmitSequence(j, tag) => self.submit(j, tag),
            LeaseClaim(Lane::Worker(w)) => self.claim(w),
            LeaseClaim(Lane::Home(j)) => self.local_claim(j),
            LeaseComplete(lane) => self.complete(lane).await,
            WorkerCrash(w) => self.crash(w).await,
            Disconnect(w) => self.disconnect(w).await,
            LocalPriorityYield(w) => {
                if let Some(c) = &self.clients[w].active {
                    self.driver.yield_to_local(&c.envelope);
                }
                let m = &mut self.model.members[w];
                assert_eq!(
                    self.driver.credit(self.clients[w].lane, false).is_ok(),
                    m.online
                );
                m.yielded = m.online;
                self.fence(w, false).await;
            }
            Resume(w) => {
                let m = &mut self.model.members[w];
                if m.yielded {
                    self.driver.credit(self.clients[w].lane, true).unwrap();
                    m.yielded = false;
                }
            }
            JobCancel(j) => self.cancel(j).await,
            CorruptFrameInjection(w) => self.corrupt(w).await,
            Replay(w) => self.replay(w).await,
        }
        self.audit();
    }

    async fn start(&mut self) {
        use Step::*;
        for w in 0..WORKERS {
            self.apply(Host(w, 0)).await;
            self.apply(Join(w)).await;
        }
        self.apply(Host(2, 1)).await;
        self.apply(SubmitSequence(0, 37)).await;
        for w in 0..2 {
            self.apply(LeaseClaim(Lane::Worker(w))).await;
            assert!(self.clients[w].active.is_some(), "M-FARM-1: vacuous trace");
        }
    }

    /// Once faults stop, existing workers finish their slices and home
    /// must be able to drain every outstanding job within its frame count.
    async fn drain(&mut self) {
        for w in 0..WORKERS {
            self.apply(Step::LeaseComplete(Lane::Worker(w))).await;
        }
        for j in 0..JOBS {
            let bound = self.model.jobs[j]
                .as_ref()
                .map_or(0, |job| job.frames.len());
            for _ in 0..bound {
                if self.runs[j].is_none() {
                    break;
                }
                self.apply(Step::LeaseClaim(Lane::Home(j))).await;
                self.apply(Step::LeaseComplete(Lane::Home(j))).await;
            }
            assert!(
                self.runs[j].is_none(),
                "M-FARM-4: unfinished work did not drain"
            );
        }
        for w in 0..WORKERS {
            self.replay(w).await;
        }
    }
}

fn job_status<'a>(status: &'a Value, label: &str) -> &'a Value {
    status["jobs"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["job"] == label)
        .expect("missing job")
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
}

#[tear_pbt::test(profile = "pr")]
fn m_farm_interleavings() {
    use Lane::*;
    use Step::*;
    let rt = runtime();
    property(r#gen::vec(step(), 1..=50), |cx, steps| {
        rt.block_on(async {
            let mut t = Trial::new();
            t.start().await;
            for op in steps {
                cx.collect(match op {
                    WorkerCrash(_) | Disconnect(_) => "link loss",
                    Revoke(_) => "revoke",
                    LocalPriorityYield(_) => "yield",
                    JobCancel(_) => "cancel",
                    CorruptFrameInjection(_) => "corrupt",
                    _ => "normal",
                });
                t.apply(op).await;
            }
            t.drain().await;
        });
    })
    .example(vec![
        Revoke(0),
        Replay(0),
        Reconnect(0),
        Host(0, 0),
        Join(0),
        LeaseClaim(Worker(0)),
        Replay(0),
    ])
    .example(vec![
        LocalPriorityYield(0),
        Resume(0),
        LeaseClaim(Worker(0)),
        CorruptFrameInjection(0),
        WorkerCrash(1),
        Revoke(2),
    ])
    .example(vec![
        SubmitSequence(1, 9),
        LeaseComplete(Worker(0)),
        LeaseClaim(Worker(0)),
        LeaseClaim(Worker(2)),
        JobCancel(0),
        Replay(1),
        LeaseComplete(Worker(2)),
    ])
    .example(vec![
        Disconnect(0),
        Reconnect(0),
        LeaseClaim(Worker(0)),
        JobCancel(0),
        Replay(0),
    ])
    .seed(0x4d46_4152_4d01)
    // Bound operations and cases, not the latency of real journal fsyncs.
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("M-FARM-1..4")
    .title("grants, lease ownership, byte delivery, cancellation and verified PNGs match the model")
    .check();
}

/// M-FARM-4: an exhausted calibration must stop at offer selection, not
/// after another manifest transfer and a fresh renderer warm-up.
#[test]
fn exhausted_calibration_stops_offers_for_this_run() {
    use Step::*;
    runtime().block_on(async {
        let mut t = Trial::new();
        t.driver.home = t.driver.home.with_mixed_profiles(true);
        let worker = peer(
            0,
            ba_farm::broker::Cohort {
                profile: [23; 32],
                ..COHORT
            },
        );
        t.clients[0].lane = worker;
        t.apply(Host(0, 0)).await;
        t.apply(Join(0)).await;
        t.apply(SubmitSequence(0, 37)).await;
        let reference = t.runs[0].as_ref().unwrap().local.unwrap().1;
        t.apply(LeaseComplete(Lane::Home(0))).await;
        let lane = t.clients[0].lane;
        for _ in 0..MAX_ATTEMPTS {
            let offer = t.driver.offer(lane).unwrap().expect("calibration retry");
            let scene = t.driver.fetch(&offer).unwrap();
            let job = t.model.jobs[0].as_mut().unwrap();
            assert_eq!(scene, job.scene);
            job.input += scene.len() + offer.descriptor_len();
            let lease = t.driver.take(&offer).unwrap().unwrap();
            assert_eq!(lease.units, [reference], "expected the shared sentinel");
            t.driver.yield_to_local(&offer);
            assert!(t.driver.held(offer.run(), lane.owner).unwrap().is_empty());
            t.driver.credit(lane, true).unwrap();
            t.audit();
        }
        assert!(
            t.driver.offer(lane).unwrap().is_none(),
            "exhausted probe re-offered the scene"
        );
        t.apply(Reconnect(0)).await;
        assert!(
            t.driver.offer(t.clients[0].lane).unwrap().is_none(),
            "reconnect reset the failed probe"
        );
        t.drain().await;
        let status = t.driver.home.snapshot();
        let job = &status["jobs"][0];
        assert_eq!(job["home_frames"], job["total"]);
        assert_eq!(job["retries"], 0);
        t.apply(SubmitSequence(0, 38)).await;
        assert!(
            t.driver.offer(t.clients[0].lane).unwrap().is_some(),
            "decline leaked into the next run"
        );
    });
}

/// M-FARM-4: a different worker can finish the lost ordinal while home
/// is still occupied. Reconnecting the old worker does not revive it.
#[test]
fn m_farm_surviving_worker_retries() {
    use Lane::Worker;
    use Step::*;
    runtime().block_on(async {
        let mut t = Trial::new();
        t.start().await;
        let lost = t.clients[0].active.as_ref().unwrap().unit.ordinal as usize;
        t.apply(WorkerCrash(0)).await;
        let total = t.model.jobs[0].as_ref().unwrap().frames.len();
        for _ in 1..total {
            t.apply(LeaseClaim(Worker(1))).await;
            t.apply(LeaseComplete(Worker(1))).await;
        }
        let recovered = &t.model.jobs[0].as_ref().unwrap().ledger[lost];
        assert_eq!(recovered.attempts, 2);
        assert_eq!(recovered.winner.unwrap().0, 1);
        t.apply(Reconnect(0)).await;
        t.apply(Replay(0)).await;
        t.drain().await;
        let snapshot = t.driver.home.snapshot();
        assert_eq!(snapshot["jobs"][0]["retries"], 1);
        assert_eq!(snapshot["jobs"][0]["lanes"][0]["verified"], total - 1);
    });
}

/// Repeated foreground demand should give the last chance to the healthy
/// home lane, not exhaust a frame's retry budget on another worker.
#[test]
fn m_farm_yield_storm() {
    use Step::*;
    runtime().block_on(async {
        let mut t = Trial::new();
        t.start().await;
        t.apply(LocalPriorityYield(0)).await;
        t.apply(LocalPriorityYield(1)).await;
        let frames = t.model.jobs[0].as_ref().unwrap().frames.len();
        for _ in 0..frames * MAX_ATTEMPTS as usize {
            t.apply(Resume(0)).await;
            t.apply(LeaseClaim(Lane::Worker(0))).await;
            t.apply(LocalPriorityYield(0)).await;
        }
        t.drain().await;
        let snapshot = t.driver.home.snapshot();
        let job = &snapshot["jobs"][0];
        assert_eq!(job["home_frames"], frames);
        assert_eq!(job["stage"], "complete");
        assert!(job["retries"].as_u64().unwrap() > 0);
    });
}

// Also cross an OS process boundary. The child acknowledges the exact
// payload and waits for permission to return it. SIGKILL therefore lands
// mid-lease without any race against a sleep, heartbeat or render time.
#[test]
fn m_farm_sigkill() {
    const CHILD: &str = "BA_TEAR_FARM_RENDERER";
    if std::env::var_os(CHILD).is_some() {
        let mut input = std::io::stdin().lock();
        let (scene, unit): (Vec<u8>, Unit) = ba_protocol::read_frame_with_limit(&mut input, 4096)
            .unwrap()
            .unwrap();
        let png = render(&scene, unit);
        println!("\nheld {} {}", unit.ordinal, blake3::hash(&png));
        std::io::stdout().flush().unwrap();
        input.read_exact(&mut [0]).expect("parent disappeared");
        panic!("parent unexpectedly allowed publication");
    }
    runtime().block_on(async {
        let mut t = Trial::new();
        t.start().await;
        t.apply(Step::LeaseComplete(Lane::Worker(1))).await;
        let c = t.clients[0].active.as_ref().unwrap();
        let expected = format!(
            "held {} {}",
            c.unit.ordinal,
            blake3::hash(&render(&c.received, c.unit))
        );
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "m_farm_sigkill",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD, "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        ba_protocol::write_frame(child.stdin.as_mut().unwrap(), &(&c.received, c.unit)).unwrap();
        let output = BufReader::new(child.stdout.take().unwrap());
        let ready = output
            .lines()
            .map_while(Result::ok)
            .find(|line| line.starts_with("held "));
        child.kill().unwrap();
        let status = child.wait().unwrap();
        assert_eq!(ready, Some(expected));
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            assert_eq!(status.signal(), Some(libc::SIGKILL));
        }
        #[cfg(not(unix))]
        assert!(!status.success());
        t.apply(Step::WorkerCrash(0)).await;
        t.apply(Step::Disconnect(1)).await;
        t.apply(Step::Revoke(2)).await;
        t.drain().await;
        let snapshot = t.driver.home.snapshot();
        let job = &snapshot["jobs"][0];
        assert_eq!(job["retries"], 1);
        assert_eq!(job["verified"], job["total"]);
        assert_eq!(job["stage"], "complete");
        assert_eq!(job["lanes"][0]["verified"], 1);
    });
}

/// An explicit remote --worker dispatch must never initialize or probe the
/// coordinator's local renderer/GPU: the local RenderExecutor's reserve,
/// configure, execute and direct-Cycles probe hooks all stay at zero for both
/// render.frame and render.sequence, the author GPU/device state is restored,
/// and no local GPU slot is touched. The same instrumentation is proven live
/// by a local --worker home control that fails inside prepare_direct_cycles.
#[test]
fn m_farm_worker_flag_performs_zero_local_gpu_probes() {
    use ba_commands::{
        HandlerRegistry, NativeEngine, SessionState,
        handlers::render::{
            activate_cycles_device, cycles_device_reason, last_cycles_device, register,
        },
        render_executor::{self, Outcome as ExecOutcome, RenderExecutor, Task},
        render_plan,
    };
    use ba_protocol::{
        BaConfig, CommandError, ErrorCode,
        farm::{
            Device as PDevice, FarmClient, Outcome, RenderLane, Roster, RunSpec,
            Worker as RosterWorker,
        },
    };
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    };

    struct ForbiddenLocalExecutor {
        calls: Arc<AtomicUsize>,
    }

    impl RenderExecutor for ForbiddenLocalExecutor {
        fn reserve(&mut self, _: &BaConfig) -> Result<bool, CommandError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Err(CommandError::new(
                ErrorCode::InvalidState,
                "CUDA: ba-cycles-worker: requested device unavailable: HIP",
            ))
        }
        fn configure(&mut self, _: &str) -> Result<(), CommandError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Err(CommandError::new(
                ErrorCode::InvalidState,
                "unexpected local renderer configure",
            ))
        }
        fn execute(&mut self, _: Task) -> Result<ExecOutcome, CommandError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Err(CommandError::new(
                ErrorCode::InvalidState,
                "unexpected local renderer execute",
            ))
        }
        fn tick(&mut self) {}
        fn supports_direct_cycles(&self) -> bool {
            true
        }
        fn prepare_direct_cycles(
            &mut self,
            _: &mut NativeEngine,
            _: &BaConfig,
        ) -> Result<String, CommandError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Err(CommandError::new(
                ErrorCode::InvalidState,
                "CUDA: ba-cycles-worker: requested device unavailable: HIP",
            ))
        }
        fn identity(&self) -> Option<Value> {
            None
        }
    }

    struct StubFarm {
        worker_id: String,
        device: PDevice,
        specs: Arc<Mutex<Vec<RunSpec>>>,
        local_only: Arc<AtomicUsize>,
    }

    fn frame_png(width: u32, height: u32, frame: i32) -> Vec<u8> {
        let r = (frame.unsigned_abs() as u8)
            .wrapping_mul(37)
            .wrapping_add(23);
        let rgba = [r, 140, 205, 255].repeat((width * height) as usize);
        ba_imaging::encode_png_rgba8(width, height, &rgba, ba_imaging::PngChannels::Rgba).unwrap()
    }

    impl FarmClient for StubFarm {
        fn roster(&self) -> Result<Roster, &'static str> {
            Ok(Roster {
                workers: vec![RosterWorker {
                    id: self.worker_id.clone(),
                    hostname: "studio-gpu".into(),
                    label: "gpu-node".into(),
                    state: "idle".into(),
                    device: self.device,
                    target: String::new(),
                    has_blood: false,
                    extensions: Vec::new(),
                }],
                aliases: Default::default(),
                offline: Vec::new(),
            })
        }
        fn roster_for(&self, _waiter: Option<[u8; 16]>) -> Result<Roster, &'static str> {
            self.roster()
        }
        fn queue_worker(&self, _worker_id: &str, _waiter: [u8; 16]) -> Result<usize, &'static str> {
            Ok(0)
        }
        fn release_worker_waiter(&self, _worker_id: &str, _waiter: [u8; 16]) {}
        fn available(&self, _session: &str) -> bool {
            true
        }
        fn local_only(&self, _session: &str, _reason: &'static str) {
            self.local_only.fetch_add(1, Ordering::SeqCst);
        }
        fn run(
            &self,
            spec: &RunSpec,
            _scene: &[u8],
            lane: &mut dyn RenderLane,
        ) -> Result<Outcome, CommandError> {
            assert_eq!(spec.worker.as_deref(), Some(self.worker_id.as_str()));
            assert_eq!(spec.recipe.device, self.device);
            self.specs.lock().unwrap().push(spec.clone());
            for (ordinal, &frame) in spec.frames.iter().enumerate() {
                let png = frame_png(spec.recipe.width, spec.recipe.height, frame);
                lane.verified(
                    Unit {
                        ordinal: ordinal as u32,
                        frame,
                        recipe_index: 0,
                    },
                    &png,
                    11,
                )?;
            }
            Ok(Outcome::Complete)
        }
    }

    struct ResetHooks;
    impl Drop for ResetHooks {
        fn drop(&mut self) {
            render_plan::install(None);
            render_executor::install(None);
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let slot_dir = dir.path().join("gpu-slots");
    std::fs::create_dir_all(&slot_dir).unwrap();
    let gpu_backend = if cfg!(target_os = "macos") {
        "METAL"
    } else {
        "OPTIX"
    };
    let expected_device = PDevice::from_backend(gpu_backend).unwrap();
    let worker_id = "cd".repeat(32);
    let specs = ba_spec::SpecRegistry::load_all();
    let mut reg = HandlerRegistry::new();
    register(&mut reg);
    let _reset = ResetHooks;

    let exec_calls = Arc::new(AtomicUsize::new(0));
    render_executor::install(Some(Box::new(ForbiddenLocalExecutor {
        calls: exec_calls.clone(),
    })));

    let make_ctx = |slot: &std::path::Path, name: &str| {
        let mut engine = NativeEngine::new().unwrap();
        engine.rna_set_str("scene.render.engine", "CYCLES").unwrap();
        engine
            .rna_set_str("scene.render.image_settings.file_format", "PNG")
            .unwrap();
        engine
            .rna_set_str("scene.render.image_settings.color_mode", "RGBA")
            .unwrap();
        let state = SessionState::new(name);
        let config = BaConfig {
            farm: true,
            cycles_device: gpu_backend.to_owned(),
            gpu_slot_prefix: Some(slot.to_path_buf()),
            ..BaConfig::default()
        };
        (engine, state, config)
    };

    // Control: the same instrumentation catches a real local GPU probe on the
    // local lane, so zero below is not a vacuous disabled hook.
    {
        let local_only = Arc::new(AtomicUsize::new(0));
        render_plan::install(Some(Box::new(StubFarm {
            worker_id: worker_id.clone(),
            device: expected_device,
            specs: Arc::new(Mutex::new(Vec::new())),
            local_only: local_only.clone(),
        })));
        let (mut engine, mut state, mut config) = make_ctx(&slot_dir, "local-control");
        engine.set_gpu_enabled(false);
        let _ = activate_cycles_device(&mut engine, "CPU").unwrap();
        let out = dir.path().join("local-control.png");
        let err = reg
            .dispatch(
                "render.frame",
                &serde_json::json!({
                    "frame": 1,
                    "path": out,
                    "width": 16,
                    "height": 16,
                    "samples": 1,
                    "engine": "CYCLES",
                    "device": "GPU",
                    "worker": "home",
                    "attach": "none",
                    "view": {"location": [0, -5, 2], "target": [0, 0, 0]},
                }),
                &mut engine,
                &mut state,
                &mut config,
                &specs,
            )
            .expect_err("control local GPU probe must fail through the stub executor");
        assert_eq!(err.code, ErrorCode::InvalidState, "{err:?}");
        assert!(
            exec_calls.load(Ordering::SeqCst) > 0,
            "control did not exercise the local GPU probe hook"
        );
        assert!(!out.exists());
    }

    for initial_gpu in [false, true] {
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let local_only = Arc::new(AtomicUsize::new(0));
        render_plan::install(Some(Box::new(StubFarm {
            worker_id: worker_id.clone(),
            device: expected_device,
            specs: recorded.clone(),
            local_only: local_only.clone(),
        })));
        let (mut engine, mut state, mut config) =
            make_ctx(&slot_dir, &format!("remote-zero-probe-{initial_gpu}"));
        if initial_gpu {
            engine.set_gpu_enabled(true);
            let (chosen, _) = activate_cycles_device(&mut engine, gpu_backend).unwrap();
            assert_eq!(chosen, gpu_backend);
        } else {
            engine.set_gpu_enabled(false);
            let (chosen, _) = activate_cycles_device(&mut engine, "CPU").unwrap();
            assert_eq!(chosen, "CPU");
        }
        let before_gpu = engine.gpu_enabled();
        let before_device = last_cycles_device();
        let before_reason = cycles_device_reason();
        let calls_before = exec_calls.load(Ordering::SeqCst);

        let out = dir.path().join(format!("remote-frame-{initial_gpu}.png"));
        let res = reg
            .dispatch(
                "render.frame",
                &serde_json::json!({
                    "frame": 7,
                    "path": out,
                    "width": 16,
                    "height": 16,
                    "samples": 1,
                    "engine": "CYCLES",
                    "device": "GPU",
                    "worker": "studio-gpu",
                    "attach": "none",
                    "view": {"location": [0, -5, 2], "target": [0, 0, 0]},
                }),
                &mut engine,
                &mut state,
                &mut config,
                &specs,
            )
            .expect("remote render.frame");
        assert_eq!(res["frame"], 7);
        assert_eq!(res["width"], 16);
        assert_eq!(res["height"], 16);
        assert_eq!(std::fs::read(&out).unwrap(), frame_png(16, 16, 7));
        assert_eq!(exec_calls.load(Ordering::SeqCst), calls_before);
        assert_eq!(local_only.load(Ordering::SeqCst), 0);
        assert_eq!(engine.gpu_enabled(), before_gpu);
        assert_eq!(last_cycles_device(), before_device);
        assert_eq!(cycles_device_reason(), before_reason);
        assert_eq!(std::fs::read_dir(&slot_dir).unwrap().count(), 0);
        {
            let specs = recorded.lock().unwrap();
            assert_eq!(specs.len(), 1);
            assert_eq!(specs[0].worker.as_deref(), Some(worker_id.as_str()));
            assert_eq!(specs[0].recipe.device, expected_device);
            assert_eq!(specs[0].frames, vec![7]);
        }

        let out_dir = dir.path().join(format!("remote-seq-{initial_gpu}"));
        let res = reg
            .dispatch(
                "render.sequence",
                &serde_json::json!({
                    "frames": [3, 4],
                    "out_dir": out_dir,
                    "width": 16,
                    "height": 16,
                    "samples": 1,
                    "chunk_size": 1,
                    "engine": "CYCLES",
                    "device": "GPU",
                    "worker": "studio-gpu",
                }),
                &mut engine,
                &mut state,
                &mut config,
                &specs,
            )
            .expect("remote render.sequence");
        assert_eq!(res["frame_count"], 2);
        for frame in [3, 4] {
            assert_eq!(
                std::fs::read(out_dir.join(format!("frame_{frame:04}.png"))).unwrap(),
                frame_png(16, 16, frame)
            );
        }
        assert_eq!(exec_calls.load(Ordering::SeqCst), calls_before);
        assert_eq!(local_only.load(Ordering::SeqCst), 0);
        assert_eq!(engine.gpu_enabled(), before_gpu);
        assert_eq!(last_cycles_device(), before_device);
        assert_eq!(cycles_device_reason(), before_reason);
        assert_eq!(std::fs::read_dir(&slot_dir).unwrap().count(), 0);
        {
            let specs = recorded.lock().unwrap();
            assert_eq!(specs.len(), 2);
            assert_eq!(specs[1].worker.as_deref(), Some(worker_id.as_str()));
            assert_eq!(specs[1].recipe.device, expected_device);
            assert_eq!(specs[1].frames, vec![3, 4]);
        }
    }

    let mut reset = NativeEngine::new().unwrap();
    let _ = activate_cycles_device(&mut reset, "CPU");
}
