//! Out-of-process render-farm fault runner. All state belongs to a fresh run;
//! pairing, rendering and observation use the same interfaces as the CLI and UI.
pub mod config;
mod lan;
mod process;
mod scenarios;
pub mod workloads;

use anyhow::{Context, Result, bail, ensure};
use ba_ui_rpc::binary::farm::Snapshot;
use config::{Config, Profile, Workload};
use process::{Process, capture, isolated, stop_broker};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    cell::{Cell, RefCell},
    fs, io,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::atomic::{AtomicBool, Ordering},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

/// Dedicated session name for the cloud-only Home broker hold invite.
/// `ba-daemon` binds pending invites to the session's document generation
/// without spawning a session daemon; keeping it distinct from `"chaos"`
/// prevents `session.reset` from invalidating the hold.
const HOLD_INVITE_SESSION: &str = "chaos-hold";
/// `ba-farm` keeps unredeemed (`Binding::Pending`) invites live for 300 s
/// regardless of `lifetime_s`, so renew well before expiry.
const HOLD_INVITE_RENEW_AFTER: Duration = Duration::from_secs(120);
/// `ba-daemon --farm-admin invite` accepts lifetimes in `1..=86_400` seconds.
const MAX_INVITE_LIFETIME_S: u64 = 86_400;

fn hold_invite_ttl_s(timeout_s: u64) -> u64 {
    timeout_s.clamp(60, MAX_INVITE_LIFETIME_S)
}

pub(crate) fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

pub(crate) fn status_published_at_ms(rt: &Path) -> Option<u64> {
    let bytes = fs::read(rt.join("farm/status.json")).ok()?;
    let doc: Value = serde_json::from_slice(&bytes).ok()?;
    if doc["snapshot"]["role"] != "home" {
        return None;
    }
    doc.get("published_at_ms").and_then(Value::as_u64)
}

pub(crate) fn is_transient_watch_error(err: &anyhow::Error) -> bool {
    err.chain().any(|cause| {
        cause.downcast_ref::<io::Error>().is_some_and(|e| {
            matches!(
                e.kind(),
                io::ErrorKind::ConnectionRefused
                    | io::ErrorKind::NotFound
                    | io::ErrorKind::ConnectionReset
                    | io::ErrorKind::UnexpectedEof
                    | io::ErrorKind::BrokenPipe
            )
        })
    })
}

static STOP: AtomicBool = AtomicBool::new(false);

/// Request orderly shutdown. Ctrl-C and SIGTERM use the same path as a timeout.
pub fn interrupt() {
    STOP.store(true, Ordering::Release);
}

fn check_until(deadline: Instant) -> Result<()> {
    ensure!(!STOP.load(Ordering::Acquire), "interrupted");
    ensure!(Instant::now() < deadline, "run deadline reached");
    Ok(())
}

struct Harness {
    cfg: Config,
    root: PathBuf,
    rt: PathBuf,
    workers: Vec<lan::Lane>,
    deadline: Instant,
    home_id: String,
    private: tempfile::TempDir,
    viewers: Vec<RefCell<lan::Viewer>>,
    cloud_pending: Cell<bool>,
    hold_invite: RefCell<Option<(String, Instant)>>,
    resumed: RefCell<Option<Child>>,
    closed: bool,
    store: bool,
}

struct Render(Process);
impl Render {
    fn finished(&mut self) -> Result<bool> {
        self.0.finished()
    }
    fn wait(self) -> Result<Value> {
        let text = self.0.wait()?;
        serde_json::from_str(&text).context("invalid render receipt")
    }
}

impl Harness {
    fn new(cfg: Config, root: PathBuf) -> Result<Self> {
        let deadline = Instant::now() + Duration::from_secs(cfg.run.timeout_s);
        let private = tempfile::Builder::new()
            .prefix("ba-cm-")
            .tempdir_in(&cfg.home.workdir)?;
        let base = private.path().canonicalize()?;
        let rt = base.join("rt");
        for sub in ["rt", "state", "baku", "tmp"] {
            fs::create_dir(base.join(sub))?;
        }
        let loopback =
            cfg.providers.is_empty() && cfg.workers.iter().all(|w| w.transport == "local");
        let workers = cfg
            .workers
            .iter()
            .map(|w| lan::Lane::prepare(w, loopback, deadline))
            .collect::<Result<Vec<_>>>()?;
        let grants = workers
            .iter()
            .filter(|l| {
                cfg.watchers
                    .iter()
                    .any(|w| w.kind != "unix" && w.host == l.worker.host)
            })
            .map(|l| (l.id.clone(), json!("watch")))
            .collect::<serde_json::Map<_, _>>();
        fs::write(
            base.join("baku/farm-policy.json"),
            json!({
                "device":cfg.home.device,"loopback":loopback,"relay":!cfg.providers.is_empty(),
                "farm_peers":grants
            })
            .to_string(),
        )?;
        fs::write(
            base.join("baku/config.json"),
            json!({"farm":true,"cycles_device":cfg.home.device}).to_string(),
        )?;
        let mut h = Self {
            cfg,
            root,
            rt,
            workers,
            deadline,
            private,
            home_id: String::new(),
            viewers: vec![],
            cloud_pending: Cell::new(false),
            hold_invite: RefCell::new(None),
            resumed: RefCell::new(None),
            closed: false,
            store: false,
        };
        for lane in &h.workers {
            let ticket = h
                .ba(&["worker", "host", &lane.id])
                .context("authorizing private worker")?;
            lane.join(ticket.trim())
                .with_context(|| format!("pairing {}", lane.worker.name))?;
        }
        if !h.workers.is_empty() {
            let trust: Value = serde_json::from_slice(&fs::read(base.join("baku/workers.json"))?)?;
            h.home_id = trust["self_id"]
                .as_str()
                .context("missing Home identity")?
                .to_owned();
            h.ready()?;
        } else if !h.cfg.providers.is_empty() {
            // Cloud-only topology: keep a pending hold invite alive until
            // `Harness::cleanup()`. Immediately revoking the last invite makes
            // `ba-daemon` observe `!home.active()` and shut down the broker,
            // removing `watch.sock` before scenarios start.
            let started_ms = now_unix_ms();
            h.issue_hold_invite(false)?;
            h.wait_home_broker_ready(started_ms, false)?;
            if let Ok(bytes) = fs::read(base.join("baku/workers.json"))
                && let Ok(trust) = serde_json::from_slice::<Value>(&bytes)
                && let Some(id) = trust["self_id"].as_str()
            {
                h.home_id = id.to_owned();
            }
        }
        for w in h.cfg.watchers.iter().filter(|w| w.kind == "baku_ui") {
            let lane = h
                .workers
                .iter()
                .find(|l| l.worker.host == w.host)
                .context("no paired UI route")?;
            for _ in 0..w.count {
                h.viewers.push(RefCell::new(lane.viewer(
                    &w.binary,
                    &["--farm-mode", "--peer", &format!("iroh://{}", h.home_id)],
                    Stdio::null(),
                )?));
            }
        }
        Ok(h)
    }

    fn check(&self) -> Result<()> {
        check_until(self.deadline)
    }
    fn pause(&self, duration: Duration) -> Result<()> {
        let until = Instant::now() + duration;
        while let Some(left) = until.checked_duration_since(Instant::now()) {
            self.check()?;
            thread::sleep(left.min(Duration::from_millis(100)));
        }
        self.check()
    }
    fn ready(&self) -> Result<()> {
        if self.workers.is_empty() {
            return Ok(());
        }
        let expected: Vec<&str> = self.workers.iter().map(|l| l.id.as_str()).collect();
        loop {
            if let Ok(s) = self.status()
                && ready_status(&s, &expected)?
            {
                return Ok(());
            }
            self.pause(Duration::from_millis(150))
                .context("waiting for idle workers")?;
        }
    }
    fn is_cloud_only(&self) -> bool {
        self.workers.is_empty() && !self.cfg.providers.is_empty()
    }
    fn issue_hold_invite(&self, revoke_previous: bool) -> Result<String> {
        let daemon = lan::resolve_local_daemon(&self.cfg.home.ba_bin);
        let ttl = hold_invite_ttl_s(self.cfg.run.timeout_s).to_string();
        // `--farm-admin invite` requires a real stdout pipe (not a regular file).
        let out = isolated(self, daemon.to_str().context("daemon path")?)
            .args(["--farm-admin", "invite", HOLD_INVITE_SESSION, &ttl])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .output()
            .context("bootstrapping cloud-only Home broker")?;
        ensure!(out.status.success(), "failed to bootstrap Home broker");
        let parsed: Value =
            serde_json::from_slice(&out.stdout).context("invalid hold invite reply")?;
        let id = parsed["id"]
            .as_str()
            .context("hold invite reply missing id")?
            .to_owned();
        let prev = self
            .hold_invite
            .borrow_mut()
            .replace((id.clone(), Instant::now()));
        if revoke_previous && let Some((old_id, _)) = prev {
            // Revoke the previous hold only after the replacement is live so
            // `home.active()` never dips to false during renewal.
            self.revoke_hold_invite(&old_id);
        }
        Ok(id)
    }
    fn revoke_hold_invite(&self, id: &str) {
        let daemon = lan::resolve_local_daemon(&self.cfg.home.ba_bin);
        let Some(daemon_str) = daemon.to_str() else {
            return;
        };
        let Ok(mut child) = isolated(self, daemon_str)
            .args(["--farm-admin", "revoke", id])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        else {
            return;
        };
        let end = Instant::now() + Duration::from_secs(5);
        while Instant::now() < end {
            if matches!(child.try_wait(), Ok(Some(_)) | Err(_)) {
                return;
            }
            thread::sleep(Duration::from_millis(50));
        }
        let _ = child.kill();
        let _ = child.wait();
    }
    fn wait_home_broker_ready(
        &self,
        started_ms: u64,
        check_resumed_child: bool,
    ) -> Result<Snapshot> {
        let wait_until = Instant::now() + Duration::from_secs(60);
        let mut last_err: Option<String> = None;
        loop {
            self.check()?;
            if check_resumed_child
                && let Some(status) = self
                    .resumed
                    .borrow_mut()
                    .as_mut()
                    .context("missing resumed Home broker handle")?
                    .try_wait()?
            {
                anyhow::bail!("Home broker restart exited early ({status})");
            }
            let status_fresh = status_published_at_ms(&self.rt).is_some_and(|ts| ts >= started_ms);
            if self.home_fds().is_ok() && status_fresh {
                match scenarios::watch::probe_snapshot(self) {
                    Ok(snapshot) => return Ok(snapshot),
                    Err(e) if is_transient_watch_error(&e) => {
                        last_err = Some(format!("{e:#}"));
                    }
                    Err(e) => return Err(e),
                }
            }
            ensure!(
                Instant::now() < wait_until,
                "Home broker did not become ready within 60s (status_fresh={status_fresh}, last_watch_err={last_err:?})"
            );
            self.pause(Duration::from_millis(80))?;
        }
    }
    /// Spawn a stopped Home broker and wait until it is alive, has republished
    /// `status.json` at or after `restart_started_ms`, and serves a fresh
    /// `BKU1` `FarmWatch` snapshot on a rebound `watch.sock`.
    pub(crate) fn resume_home_broker(&self) -> Result<Snapshot> {
        if let Some(mut old) = self.resumed.borrow_mut().take() {
            let _ = old.kill();
            let _ = old.wait();
        }
        let mut restart_started_ms = now_unix_ms();
        while status_published_at_ms(&self.rt).is_some_and(|ts| ts >= restart_started_ms) {
            thread::sleep(Duration::from_millis(1));
            restart_started_ms = now_unix_ms();
        }
        if self.is_cloud_only() {
            // Without paired LAN workers `trust.active()` is false, so bare
            // `--farm-home --resume` exits immediately; re-issuing the hold
            // invite activates the broker with a fresh pending grant (and does
            // not increment `active_pods`, which tracks ledgered pods only).
            self.issue_hold_invite(false)?;
            return self.wait_home_broker_ready(restart_started_ms, false);
        }
        let daemon = lan::resolve_local_daemon(&self.cfg.home.ba_bin);
        *self.resumed.borrow_mut() = Some(
            isolated(self, daemon.to_str().context("daemon path")?)
                .args(["--farm-home", "--resume"])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .context("restart Home broker")?,
        );
        self.wait_home_broker_ready(restart_started_ms, true)
    }
    /// `SIGKILL` the running Home broker and wait for a clean, fully rebound
    /// replacement.
    pub(crate) fn restart_home_broker(&self) -> Result<(f64, Snapshot)> {
        let start = Instant::now();
        stop_broker(&self.rt, "KILL")?;
        let snapshot = self.resume_home_broker()?;
        Ok((start.elapsed().as_secs_f64(), snapshot))
    }
    /// Ensure the Home broker and `watch.sock` are live before a scenario that
    /// depends on `BKU1` `FarmWatch`, renewing the cloud-only hold invite
    /// before `ba-farm`'s 300 s pending-invite TTL expires.
    pub(crate) fn ensure_home_broker_alive(&self) -> Result<()> {
        let alive = self.home_fds().is_ok() && scenarios::watch::probe_snapshot(self).is_ok();
        if alive {
            if self.is_cloud_only() {
                let needs_renew = self
                    .hold_invite
                    .borrow()
                    .as_ref()
                    .is_none_or(|(_, issued)| issued.elapsed() >= HOLD_INVITE_RENEW_AFTER);
                if needs_renew {
                    self.issue_hold_invite(true)?;
                }
            }
            return Ok(());
        }
        self.resume_home_broker()?;
        self.ready()
    }
    fn status(&self) -> Result<Value> {
        let mut doc: Value = serde_json::from_slice(&fs::read(self.rt.join("farm/status.json"))?)?;
        ensure!(doc["snapshot"]["role"] == "home", "missing Home snapshot");
        Ok(doc["snapshot"].take())
    }
    fn command(&self) -> Command {
        let mut cmd = isolated(self, &self.cfg.home.ba_bin);
        cmd.args(["--session", "chaos"]);
        cmd
    }
    fn ba(&self, args: &[&str]) -> Result<String> {
        self.check()?;
        capture(self.command().args(args), self.deadline)
            .with_context(|| args.first().unwrap_or(&"ba").to_string())
    }
    fn run_blood(&self, script: &Path) -> Result<String> {
        self.check()?;
        let mut cmd = self.command();
        if let Some(parent) = script.parent() {
            cmd.current_dir(parent);
        }
        cmd.args(["run", script.to_str().context("script path")?, "--no-qa"]);
        process::capture_diag(&mut cmd, self.deadline)
            .with_context(|| format!("ba run {}", script.display()))
    }
    fn open(&self, w: &Workload) -> Result<()> {
        let scripts = self.private.path().join("tmp/workloads");
        fs::create_dir_all(&scripts)?;
        if w.scene == "synthetic" {
            self.ba(&["session.reset"])?;
            let script = scripts.join(format!("synthetic_{}.blood", w.frames));
            fs::write(&script, workloads::synthetic_blood(w.frames))?;
            self.run_blood(&script)?;
        } else if w.scene == "physics" {
            self.ba(&["session.reset"])?;
            let blend = scripts.join(format!("physics_{}.blend", w.frames));
            let script = scripts.join(format!("physics_{}.blood", w.frames));
            fs::write(
                &script,
                workloads::physics_blood(w.frames, false, false, Some(&blend), None),
            )?;
            self.run_blood(&script)?;
            self.ba(&["session.open", "--path", blend.to_str().context("blend path")?])?;
        } else if w.scene.ends_with(".blood") {
            self.ba(&["session.reset"])?;
            self.run_blood(Path::new(&w.scene))?;
        } else {
            self.ba(&["session.open", "--path", &w.scene])?;
        }
        Ok(())
    }
    fn render_args(&self, w: &Workload, out: &Path) -> Vec<String> {
        vec![
            "render.sequence".into(),
            "--out_dir".into(),
            out.display().to_string(),
            "--frame_start".into(),
            "1".into(),
            "--frame_end".into(),
            w.frames.to_string(),
            "--width".into(),
            w.width.to_string(),
            "--height".into(),
            w.height.to_string(),
            "--samples".into(),
            w.samples.to_string(),

            "--device".into(),
            if self.cfg.home.device == "CPU" {
                "CPU"
            } else {
                "GPU"
            }
            .into(),
            "--farm_calibration".into(),
            w.calibration.clone(),
            "--detail".into(),
        ]
    }
    fn render(&self, w: &Workload, out: &Path, extra: &[&str]) -> Result<Render> {
        self.check()?;
        let mut cmd = self.command();
        cmd.args(self.render_args(w, out)).args(extra);
        Ok(Render(Process::spawn(&mut cmd, self.deadline)?))
    }
    fn audit(&self, w: &Workload, out: &Path) -> Result<Vec<String>> {
        let names = fs::read_dir(out)?
            .map(|f| Ok(f?.file_name()))
            .collect::<std::io::Result<Vec<_>>>()?;
        let count = names
            .iter()
            .filter(|f| Path::new(f).extension().is_some_and(|e| e == "png"))
            .count();
        ensure!(
            count == w.frames as usize,
            "expected {} PNGs at publication, found {count}",
            w.frames
        );
        (1..=w.frames)
            .map(|i| {
                self.check()?;
                let data = fs::read(out.join(format!("frame_{i:04}.png")))?;
                let png = image::load_from_memory_with_format(&data, image::ImageFormat::Png)?;
                ensure!(
                    (png.width(), png.height()) == (w.width, w.height),
                    "frame {i} dimensions"
                );
                Ok(format!("{:x}", Sha256::digest(data)))
            })
            .collect()
    }
    fn cleanup(&mut self) -> Result<Value> {
        if self.closed {
            return Ok(json!({}));
        }
        let mut failures = vec![];
        self.viewers.clear();
        for l in &self.workers {
            if let Err(e) = l.cleanup() {
                failures.push(format!("{}: {e}", l.worker.name))
            }
        }
        // Cleanup has an independent, finite time budget even after interruption.
        if let Err(e) = process::shutdown(self) {
            failures.push(e.to_string())
        }
        if let Some((id, _)) = self.hold_invite.get_mut().take() {
            self.revoke_hold_invite(&id);
        }
        if let Err(e) = stop_broker(&self.rt, "TERM") {
            failures.push(e.to_string())
        }
        if let Some(child) = self.resumed.get_mut() {
            let _ = child.kill();
            let _ = child.wait();
        }
        if self.cloud_pending.get() {
            failures.push("provider ledger needs reconciliation".to_owned());
        }
        if !failures.is_empty() {
            // Keep the original absolute roots: a running provider reaper
            // reopens the registry and ledger there on every tick.
            self.private.disable_cleanup(true);
            anyhow::bail!(
                "teardown: {}; retained private state at {}",
                failures.join("; "),
                self.private.path().display()
            );
        }
        self.closed = true;
        Ok(json!({"workers_released":self.workers.len(),"home_stopped":true}))
    }
}
impl Drop for Harness {
    fn drop(&mut self) {
        let _ = self.cleanup();
    }
}



#[derive(Default, serde::Serialize)]
struct Report {
    checks: Vec<Value>,
    failures: usize,
}
impl Report {
    fn record(&mut self, name: &str, result: Result<Value>) {
        let row = match result {
            Ok(measurements) => {
                json!({"scenario":name,"status":"pass","measurements":measurements})
            }
            Err(e) => {
                self.failures += 1;
                eprintln!("{name}: {e:#}");
                json!({"scenario":name,"status":"fail","error":format!("{e:#}")})
            }
        };
        self.checks.push(row);
    }
    fn write(&self, root: &Path) -> Result<()> {
        fs::write(root.join("report.json"), serde_json::to_vec_pretty(self)?)?;
        let mut md =
            String::from("# Farm fault report\n\n|Scenario|Result|Evidence|\n|---|---|---|\n");
        for row in &self.checks {
            let data = row.get("error").unwrap_or(&row["measurements"]);
            md.push_str(&format!(
                "|{}|{}|{}|\n",
                row["scenario"].as_str().unwrap(),
                row["status"].as_str().unwrap(),
                data.to_string().replace('|', "\\|").replace('\n', " ")
            ));
        }
        fs::write(root.join("report.md"), md)?;
        Ok(())
    }
}

fn suite(h: &mut Harness, r: &mut Report) -> Result<()> {
    let selection = h.cfg.run.scenarios.clone();
    let selected = |id: &str| {
        selection.is_empty()
            || selection
                .iter()
                .any(|s| config::canonical_scenario(s) == Some(id))
    };
    let workloads = h.cfg.workloads.clone();
    let w = &workloads[0];
    h.open(w)?;
    if selected("F5") {
        r.record(
            "F5",
            h.ensure_home_broker_alive()
                .and_then(|()| scenarios::watch::storm(h)),
        );
    }
    for lane in &h.workers {
        for fault in &lane.worker.faults {
            h.check()?;
            let id = config::fault_id(fault);
            if !selected(id) {
                continue;
            }
            h.ready()?;
            r.record(
                &format!("{id}-{}-{fault}", lane.worker.name),
                scenarios::lan::exercise(h, w, lane, fault),
            );
        }
    }
    let cloud_only = h.is_cloud_only();
    let mut crashed = false;
    let mut cancelled = false;
    let mut endurance_ran = false;
    let mut physics_ran = false;
    for p in h.cfg.providers.iter().filter(|p| {
        selected("F9")
            || selected("F6")
            || selected("G8")
            || selected("H3")
            || (selected("F4") && p.count >= 3)
            || (cloud_only && (selected("F7") || selected("F10")))
    }) {
        let mut cloud = scenarios::cloud::Cloud::setup(h, p)?;
        if p.count >= 3 && selected("F4") {
            r.record(
                &format!("F4-{}", p.name),
                scenarios::cloud::loss(h, w, p, &mut cloud),
            );
        }
        h.check()?;
        if selected("F6") {
            r.record(
                &format!("F6-{}", p.name),
                h.ensure_home_broker_alive()
                    .and_then(|()| scenarios::cloud::reuse(h, w, p, &mut cloud)),
            );
        }
        if selected("G8") {
            r.record(
                &format!("G8-reconcile_null_id_wedge_chaos-{}", p.name),
                h.ensure_home_broker_alive()
                    .and_then(|()| scenarios::ext_reconcile::reconcile_null_id_wedge(h, w, p, &cloud)),
            );
        }
        if selected("H3") {
            h.ready()?;
            let args = cloud.render_flags();
            let flags: Vec<_> = args.iter().map(String::as_str).collect();
            r.record(
                &format!("H3-physics_farm_chaos-{}", p.name),
                scenarios::physics::run(h, w, &p.name, &flags),
            );
            physics_ran = true;
            // Restore the primary workload for subsequent scenarios.
            h.open(w)?;
        }
        if cloud_only && selected("F7") && !cancelled {
            h.ready()?;
            let args = cloud.render_flags();
            let flags: Vec<_> = args.iter().map(String::as_str).collect();
            r.record(
                "F7",
                h.ensure_home_broker_alive()
                    .and_then(|()| scenarios::jobs::cancel(h, w, &flags)),
            );
            cancelled = true;
        }
        if cloud_only && selected("F10") && !endurance_ran {
            let args = cloud.render_flags();
            let flags: Vec<_> = args.iter().map(String::as_str).collect();
            for ew in &workloads {
                h.ready()?;
                h.open(ew)?;
                r.record(
                    &format!("F10-{}", ew.name),
                    h.ensure_home_broker_alive()
                        .and_then(|()| scenarios::endurance(h, ew, &flags)),
                );
            }
            endurance_ran = true;
            // Restore the primary workload for F9 and subsequent scenarios.
            h.open(w)?;
        }
        if selected("F9") && !crashed {
            h.ready()?;
            let args = cloud.render_flags();
            let flags: Vec<_> = args.iter().map(String::as_str).collect();
            r.record(
                "F9",
                h.ensure_home_broker_alive()
                    .and_then(|()| scenarios::crash(h, w, &flags)),
            );
            crashed = true;
        }
        let audit = cloud.cleanup(h);
        let clean = audit.is_ok();
        r.record(&format!("F11-{}", p.name), audit);
        ensure!(clean, "provider cleanup incomplete");
    }
    if selected("F7") && !cancelled {
        h.ready()?;
        r.record(
            "F7",
            h.ensure_home_broker_alive()
                .and_then(|()| scenarios::jobs::cancel(h, w, &[])),
        );
    }
    if selected("F9") && !crashed {
        h.ready()?;
        r.record(
            "F9",
            h.ensure_home_broker_alive()
                .and_then(|()| scenarios::crash(h, w, &[])),
        );
    }
    for w in workloads.iter().filter(|_| selected("F10") && !endurance_ran) {
        h.ready()?;
        h.open(w)?;
        r.record(
            &format!("F10-{}", w.name),
            h.ensure_home_broker_alive()
                .and_then(|()| scenarios::endurance(h, w, &[])),
        );
    }
    if selected("G1") {
        h.check()?;
        r.record(
            "G1-async_late_join_p2p_swarm",
            scenarios::swarm_cloud::async_late_join_p2p_swarm(h),
        );
    }
    if selected("G2") {
        h.check()?;
        r.record(
            "G2-cloud_only_and_crosscheck_fault",
            scenarios::swarm_cloud::cloud_only_and_crosscheck_fault(h),
        );
    }
    if selected("G3") {
        h.check()?;
        r.record(
            "G3-high_rtt_bdp_and_ttl_renewal",
            scenarios::swarm_cloud::high_rtt_bdp_and_ttl_renewal(h),
        );
    }
    if selected("G4") {
        h.check()?;
        r.record(
            "G4-nonblocking_status_storm",
            scenarios::swarm_cloud::nonblocking_status_storm(h),
        );
    }
    if selected("G5") {
        h.check()?;
        r.record(
            "G5-short_job_upload_eta_guard",
            scenarios::swarm_cloud::short_job_upload_eta_guard(h),
        );
    }
    if selected("G6") {
        h.check()?;
        r.record(
            "G6-runpod_region_and_volume_wiring",
            scenarios::swarm_cloud::runpod_region_and_volume_wiring(h),
        );
    }
    if selected("G7") {
        h.check()?;
        r.record(
            "G7-portable_ext_p2p_chaos",
            scenarios::ext_reconcile::portable_ext_p2p(h),
        );
    }
    if selected("G9") {
        h.check()?;
        r.record(
            "G9-lan_peer_cloud_broker",
            scenarios::swarm_cloud::lan_peer_cloud_broker(h),
        );
    }
    if selected("G10") {
        h.check()?;
        r.record(
            "G10-cloud_in_dc_remote_run",
            scenarios::swarm_cloud::cloud_in_dc_remote_run(h),
        );
    }
    if selected("G11") {
        h.check()?;
        r.record(
            "G11-remote_run_p2p_kill_telemetry",
            scenarios::swarm_cloud::remote_run_p2p_kill_telemetry(h),
        );
    }
    if selected("G12") {
        h.check()?;
        r.record(
            "G12-url_ext_and_multi_cluster_p2p",
            scenarios::swarm_cloud::url_ext_and_multi_cluster_p2p(h),
        );
    }
    if selected("G13") {
        h.check()?;
        r.record(
            "G13-udp_loss_jitter_and_cut_chaos",
            scenarios::swarm_cloud::udp_loss_jitter_and_cut_chaos(h),
        );
    }
    if selected("H1") {
        h.check()?;
        r.record("H1-warm_exr_chaos", scenarios::warm_exr::run(h));
    }
    if selected("H2") {
        h.check()?;
        r.record(
            "H2-preview_bku1_chaos",
            h.ensure_home_broker_alive()
                .and_then(|()| scenarios::preview_bku1::run(h)),
        );
    }
    if selected("H3") && !physics_ran {
        h.check()?;
        h.ready()?;
        r.record(
            "H3-physics_farm_chaos",
            scenarios::physics::run(h, w, "local", &[]),
        );
    }
    if selected("H4") {
        h.check()?;
        r.record("H4-dual_role_frame_chaos", scenarios::dual_role::run(h));
    }
    if !selected("F8") {
        return Ok(());
    }
    // Start the verified-store session only for repair. Cache hits must
    // never silently take the place of production leases in fault tests.
    h.ba(&["session.shutdown"])?;
    h.store = true;
    let mut repair = w.clone();
    repair.scene = "synthetic".into();
    repair.frames = repair.frames.clamp(4, 12);
    h.open(&repair)?;
    r.record("F8", scenarios::jobs::repair(h, &repair));
    Ok(())
}

/// Execute a validated configuration on Home. Each run has its own output
/// directory and independent, disposable pairing and session roots.
pub fn run(mut cfg: Config) -> Result<PathBuf> {
    cfg.validate()?;
    ensure!(
        cfg.home.host == "local",
        "remote Home must be invoked through the CLI"
    );
    fs::create_dir_all(&cfg.home.workdir)?;
    cfg.home.workdir = cfg.home.workdir.canonicalize()?;
    fs::create_dir_all(&cfg.run.output_dir)?;
    let root = tempfile::Builder::new()
        .prefix("run-")
        .tempdir_in(cfg.run.output_dir.canonicalize()?)?
        .keep();
    eprintln!("Report directory: {}", root.display());
    let mut r = Report::default();
    match Harness::new(cfg, root.clone()) {
        Ok(mut h) => {
            if let Err(e) = suite(&mut h, &mut r) {
                r.record("suite", Err(e))
            }
            r.record("F11", h.cleanup());
        }
        Err(e) => r.record("setup", Err(e)),
    }
    r.write(&root)?;
    ensure!(
        r.failures == 0,
        "{} failed checks; see {}",
        r.failures,
        root.join("report.json").display()
    );
    Ok(root)
}

fn ready_status(s: &Value, expected_ids: &[&str]) -> Result<bool> {
    if let Some(ws) = s["workers"].as_array()
        && expected_ids
            .iter()
            .all(|id| ws.iter().any(|w| w["id"] == *id && w["state"] == "idle"))
    {
        return Ok(true);
    }
    if let Some(reason) = s["reason"].as_str()
        && matches!(reason, "abi_mismatch" | "no_sandbox" | "revoked")
    {
        bail!("Home refused worker registration ({reason}): {s}");
    }
    if let Some(ws) = s["workers"].as_array() {
        for w in ws {
            if expected_ids.iter().any(|id| w["id"] == *id)
                && let Some(reason) = w["reason"].as_str()
                && matches!(reason, "abi_mismatch" | "no_sandbox" | "revoked")
            {
                bail!("worker {} refused ({reason}): {w}", w["id"]);
            }
        }
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hold_invite_ttl_clamps_to_daemon_bounds() {
        assert_eq!(hold_invite_ttl_s(1), 60);
        assert_eq!(hold_invite_ttl_s(60), 60);
        assert_eq!(hold_invite_ttl_s(3600), 3600);
        assert_eq!(hold_invite_ttl_s(86_400), 86_400);
        assert_eq!(hold_invite_ttl_s(604_800), 86_400);
    }

    #[test]
    fn status_published_at_ms_reads_only_home_envelopes() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(status_published_at_ms(dir.path()), None);
        let farm = dir.path().join("farm");
        fs::create_dir_all(&farm).unwrap();
        let path = farm.join("status.json");

        fs::write(&path, b"not-json").unwrap();
        assert_eq!(status_published_at_ms(dir.path()), None);

        fs::write(
            &path,
            json!({"v": 1, "published_at_ms": 42, "snapshot": {"role": "worker"}}).to_string(),
        )
        .unwrap();
        assert_eq!(status_published_at_ms(dir.path()), None);

        fs::write(
            &path,
            json!({"v": 1, "published_at_ms": 1_700_000_123_456u64, "snapshot": {"role": "home"}})
                .to_string(),
        )
        .unwrap();
        assert_eq!(status_published_at_ms(dir.path()), Some(1_700_000_123_456));
    }

    #[test]
    fn transient_watch_error_matches_rebind_io_kinds() {
        for kind in [
            io::ErrorKind::ConnectionRefused,
            io::ErrorKind::NotFound,
            io::ErrorKind::ConnectionReset,
            io::ErrorKind::UnexpectedEof,
            io::ErrorKind::BrokenPipe,
        ] {
            let err = anyhow::Error::new(io::Error::from(kind)).context("connecting watch.sock");
            assert!(is_transient_watch_error(&err), "expected transient: {kind:?}");
        }
        let perm =
            anyhow::Error::new(io::Error::from(io::ErrorKind::PermissionDenied)).context("watch");
        assert!(!is_transient_watch_error(&perm));
        assert!(!is_transient_watch_error(&anyhow::anyhow!("watch refused: 7")));
    }

    #[test]
    fn ready_status_fails_fast_on_abi_mismatch() {
        let warming = json!({"role": "home", "workers": [{"id": "w1", "state": "warming"}]});
        assert!(!ready_status(&warming, &["w1"]).unwrap());

        let refused = json!({"role": "home", "reason": "abi_mismatch", "workers": []});
        let err = ready_status(&refused, &["w1"]).unwrap_err();
        assert!(err.to_string().contains("abi_mismatch"), "{err}");

        let worker_refused = json!({
            "role": "home",
            "workers": [{"id": "w1", "state": "unavailable", "reason": "abi_mismatch"}]
        });
        assert!(ready_status(&worker_refused, &["w1"]).is_err());

        let idle = json!({"role": "home", "workers": [{"id": "w1", "state": "idle"}]});
        assert!(ready_status(&idle, &["w1"]).unwrap());
    }
}
