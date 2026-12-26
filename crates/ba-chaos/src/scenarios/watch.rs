//! Every subscription has a distinct delta cursor. A failure, including an
//! early EOF, is reported by the reader; no reconnect can mask a refusal.
use crate::{Harness, Process, Profile, config::Watcher};
use anyhow::{Context, Result, bail, ensure};
use ba_ui_rpc::binary::{
    self, Call, Frame, Response,
    farm::{Snapshot, Watch},
};
use serde_json::{Value, json};
use std::{
    io::{BufReader, Read},
    net::Shutdown,
    process::Stdio,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

fn next(input: &mut impl Read, watch: &mut Watch) -> Result<()> {
    loop {
        let frame = Frame::read(input, 1)?;
        match frame.response {
            Response::FarmWatch {} => {
                watch.apply(&frame.buffers[0])?;
                return Ok(());
            }
            Response::Heartbeat {} => continue,
            Response::Error { code, .. } => bail!("watch refused: {code}"),
            _ => bail!("unexpected watch response"),
        }
    }
}

fn next_poll(input: &mut impl Read, watch: &mut Watch) -> Result<bool> {
    let frame = Frame::read(input, 1)?;
    match frame.response {
        Response::FarmWatch {} => {
            watch.apply(&frame.buffers[0])?;
            Ok(true)
        }
        Response::Heartbeat {} => Ok(false),
        Response::Error { code, .. } => bail!("watch refused: {code}"),
        _ => bail!("unexpected watch response"),
    }
}

pub fn subscribe(h: &Harness) -> Result<impl Iterator<Item = Result<Snapshot>> + '_> {
    let socket = binary::connect(&h.rt, None, 1, &Call::FarmWatch {})?;
    socket.set_read_timeout(Some(Duration::from_secs(5)))?;
    let mut input = BufReader::new(socket);
    let mut watch = Watch::new();
    Ok(std::iter::from_fn(move || {
        Some(
            h.check()
                .and_then(|_| next(&mut input, &mut watch))
                .map(|_| watch.snapshot().clone()),
        )
    }))
}

/// Like [`subscribe`], but yields `Ok(None)` on `Heartbeat` frames so callers
/// can check `render.finished()` / `job.status` and deadlines without waiting
/// for the next telemetry delta.
pub fn subscribe_poll(h: &Harness) -> Result<impl Iterator<Item = Result<Option<Snapshot>>> + '_> {
    let socket = binary::connect(&h.rt, None, 1, &Call::FarmWatch {})?;
    socket.set_read_timeout(Some(Duration::from_secs(5)))?;
    let mut input = BufReader::new(socket);
    let mut watch = Watch::new();
    Ok(std::iter::from_fn(move || {
        Some(
            h.check()
                .and_then(|_| next_poll(&mut input, &mut watch))
                .map(|updated| updated.then(|| watch.snapshot().clone())),
        )
    }))
}

/// Consume frames from [`subscribe_poll`] until the first `FarmWatch` snapshot.
pub fn initial_snapshot(
    stream: &mut impl Iterator<Item = Result<Option<Snapshot>>>,
) -> Result<Snapshot> {
    loop {
        if let Some(snapshot) = stream.next().context("missing initial snapshot")?? {
            return Ok(snapshot);
        }
    }
}

/// Open a `BKU1` `FarmWatch` subscription and read a single initial snapshot.
pub fn probe_snapshot(h: &Harness) -> Result<Snapshot> {
    subscribe(h)?.next().context("missing initial snapshot")?
}

struct Client {
    stop: Arc<AtomicBool>,
    packets: Arc<AtomicUsize>,
    close: Option<Box<dyn FnOnce()>>,
    task: Option<JoinHandle<Result<()>>>,
}
impl Client {
    fn start(h: &Harness, w: &Watcher) -> Result<Self> {
        let (reader, close): (Box<dyn Read + Send>, Box<dyn FnOnce()>) = if w.kind == "iroh" {
            let lane = h
                .workers
                .iter()
                .find(|l| l.worker.host == w.host)
                .context("missing paired viewer")?;
            let mut bridge = lane.viewer(
                &w.binary,
                &["--peer", &h.home_id, "farm-watch"],
                Stdio::piped(),
            )?;
            let out = bridge.child.stdout.take().context("missing bridge pipe")?;
            (Box::new(out), Box::new(move || drop(bridge)))
        } else {
            let s = binary::connect(&h.rt, None, 1, &Call::FarmWatch {})?;
            s.set_read_timeout(Some(Duration::from_secs(5)))?;
            let control = s.try_clone()?;
            (
                Box::new(s),
                Box::new(move || {
                    let _ = control.shutdown(Shutdown::Both);
                }),
            )
        };
        let packets = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let (count, done) = (packets.clone(), stop.clone());
        let task = thread::spawn(move || {
            let mut input = BufReader::new(reader);
            let mut watch = Watch::new();
            while !done.load(Ordering::Acquire) {
                if let Err(e) = next(&mut input, &mut watch) {
                    if done.load(Ordering::Acquire)
                        && e.downcast_ref::<std::io::Error>().is_some_and(|e| {
                            matches!(
                                e.kind(),
                                std::io::ErrorKind::UnexpectedEof
                                    | std::io::ErrorKind::ConnectionReset
                                    | std::io::ErrorKind::BrokenPipe
                            )
                        })
                    {
                        break;
                    }
                    return Err(e);
                }
                count.fetch_add(1, Ordering::Release);
            }
            Ok(())
        });
        Ok(Self {
            stop,
            packets,
            close: Some(close),
            task: Some(task),
        })
    }
    fn finish(&mut self) -> Result<usize> {
        self.stop.store(true, Ordering::Release);
        if let Some(close) = self.close.take() {
            close()
        }
        if let Some(task) = self.task.take() {
            task.join()
                .map_err(|_| anyhow::anyhow!("watch reader panicked"))??;
        }
        Ok(self.packets.load(Ordering::Acquire))
    }
}
impl Drop for Client {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

pub fn storm(h: &Harness) -> Result<Value> {
    let specs = h
        .cfg
        .watchers
        .iter()
        .filter(|w| w.kind != "baku_ui")
        .flat_map(|w| std::iter::repeat_n(w, w.count))
        .collect::<Vec<_>>();
    ensure!(specs.len() >= 30, "F5 requires at least 30 clients");
    let before = h.home_fds()?;
    let mut clients = specs
        .iter()
        .map(|w| Client::start(h, w))
        .collect::<Result<Vec<_>>>()?;
    let waves = match h.cfg.run.profile {
        Profile::Quick => 4,
        Profile::Standard => 12,
        Profile::Nightmare => 30,
    };
    let mut packets = 0;
    let mut opens = clients.len();
    for wave in 0..=waves {
        let hammer = [
            Process::spawn(h.command().arg("status"), h.deadline)?,
            Process::spawn(h.command().arg("status"), h.deadline)?,
        ];
        let until = Instant::now() + Duration::from_secs(12);
        loop {
            let mut ready = true;
            for c in &mut clients {
                if c.task.as_ref().is_some_and(JoinHandle::is_finished) {
                    c.finish()?;
                    bail!("watch closed unexpectedly")
                }
                ready &= c.packets.load(Ordering::Acquire) >= 2;
            }
            if ready {
                break;
            }
            ensure!(Instant::now() < until, "watch stalled");
            h.pause(Duration::from_millis(20))?;
        }
        if wave < waves {
            for i in (wave % 2..clients.len()).step_by(2) {
                packets += clients[i].finish()?;
                clients[i] = Client::start(h, specs[i])?;
                opens += 1;
            }
        }
        for p in hammer {
            p.wait()?;
        }
    }
    for client in &mut clients {
        packets += client.finish()?;
    }
    let end = Instant::now() + Duration::from_secs(5);
    let after = loop {
        h.pause(Duration::from_millis(100))?;
        let now = h.home_fds()?;
        if now == before {
            break now;
        }
        ensure!(Instant::now() < end, "broker FD count {before} -> {now}");
    };
    Ok(
        json!({"clients":clients.len(),"generations":opens,"snapshots":packets,"churn_waves":waves,
        "cli_commands":2*(waves+1),"fd_before":before,"fd_after":after,"fd_delta":0,"sequence_gaps":0,"stream_errors":0}),
    )
}

pub(super) fn verify_routes(h: &Harness) -> Result<()> {
    for w in h.cfg.watchers.iter().filter(|v| v.kind == "iroh") {
        let mut client = Client::start(h, w)?;
        let end = Instant::now() + Duration::from_secs(15);
        while client.packets.load(Ordering::Acquire) == 0 {
            if client.task.as_ref().is_some_and(JoinHandle::is_finished) {
                client.finish()?;
                anyhow::bail!("paired viewer closed")
            }
            ensure!(Instant::now() < end, "no full snapshot after restart");
            h.pause(Duration::from_millis(30))?;
        }
        client.finish()?;
    }
    Ok(())
}
