//! `cargo run --release -p ba-ui-rpc --example edit_probe -- [PEER [PROJECT_ID]] [--frames N] [--shot ID] [--disposable]`
//!
//! Uses BAKU_RUNTIME_DIR (default ~/.baku). No arguments lists peer IDs;
//! a label lists projects. Only --disposable switches takes and builds.
//! "Cold" is the first pass here; the probe never flushes host caches.
use ba_protocol::transport::Stream;
use ba_ui_rpc::binary::{self, Call, EditOp, EditShot, EditTake, EditView, Frame, Response};
use std::{
    io::{BufReader, Error, Result},
    path::PathBuf,
    sync::atomic::{AtomicU32, Ordering},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

const USAGE: &str = "edit_probe [PEER [PROJECT_ID]] [--frames N] [--shot ID] [--disposable]\n\
    --frames N (default 24, range 1..1024) caps distinct frames per take\n\
    --disposable changes the pick and builds the named project";
const HD: (u32, u32) = (1920, 1080);

struct Probe {
    root: PathBuf,
    peer: Option<String>,
    project: String,
    next: AtomicU32,
    epoch: u64,
}

// Each local BKU1 stream maps to a request stream on the peer connection.
struct Pending {
    stream: Stream,
    call: Call,
    id: u32,
    start: Instant,
}

impl Pending {
    fn read(self) -> Result<Frame> {
        let mut reader = BufReader::new(self.stream);
        loop {
            let frame = Frame::read(&mut reader, self.id)?;
            if !self.call.accepts(frame.response.op()) {
                return Err(Error::other("unexpected BKU1 reply"));
            }
            if !matches!(frame.response, Response::Heartbeat {}) {
                return Ok(frame);
            }
        }
    }

    fn finish(self) -> Result<(Frame, Duration)> {
        let start = self.start;
        let frame = self.read()?;
        if let Response::Error {
            code,
            message,
            fix_hint,
        } = frame.response
        {
            return Err(Error::other(format!("{code}: {message} {fix_hint}")));
        }
        Ok((frame, start.elapsed()))
    }

    fn sample(self) -> Result<Sample> {
        let Call::EditFrame {
            source_frame,
            slot,
            generation,
            max_width,
            max_height,
            ..
        } = self.call
        else {
            return Err(Error::other("expected frame request"));
        };
        let (frame, rtt) = self.finish()?;
        let Response::EditFrame {
            width,
            height,
            format: 2,
            source_frame: source,
            slot: lane,
            generation: gen_id,
            ..
        } = frame.response
        else {
            return Err(Error::other("expected JPEG metadata"));
        };
        let [jpeg] = frame.buffers.as_slice() else {
            return Err(Error::other("expected one JPEG buffer"));
        };
        if (source, lane, gen_id) != (source_frame, slot, generation)
            || width > max_width
            || height > max_height
            || !jpeg.starts_with(&[0xff, 0xd8])
            || !jpeg.ends_with(&[0xff, 0xd9])
        {
            return Err(Error::other("mismatched or invalid JPEG frame"));
        }
        Ok(Sample {
            rtt,
            bytes: jpeg.len(),
            width,
            height,
        })
    }
}

fn ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.
}

impl Probe {
    fn send(&self, call: Call) -> Result<Pending> {
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        let start = Instant::now();
        let stream = binary::connect(&self.root, self.peer.as_deref(), id, &call)?;
        Ok(Pending {
            stream,
            call,
            id,
            start,
        })
    }

    fn request(&self, name: &str, call: Call) -> Result<Response> {
        let (frame, elapsed) = self.send(call)?.finish()?;
        println!(
            "{name} RTT={:.2}ms bytes={}",
            ms(elapsed),
            frame.response.prefix(0, 0)?.len()
        );
        Ok(frame.response)
    }

    fn snapshot(&self, name: &str, since_rev: Option<u64>) -> Result<Option<EditView>> {
        let Response::EditSnapshot { snapshot } = self.request(
            name,
            Call::EditSnapshot {
                project_id: self.project.clone(),
                since_rev,
            },
        )?
        else {
            return Err(Error::other("expected snapshot"));
        };
        Ok(snapshot)
    }

    fn jpeg(&self, lane: &Lane<'_>, source_frame: i32, size: (u32, u32)) -> Result<Pending> {
        self.send(Call::EditFrame {
            project_id: self.project.clone(),
            shot: lane.shot.id.clone(),
            take: lane.take.id.clone(),
            source_frame,
            max_width: size.0,
            max_height: size.1,
            format: 2,
            slot: lane.slot,
            generation: u64::from(self.next.load(Ordering::Relaxed)),
            client_id: self.epoch,
            prefetch: false,
        })
    }

    fn pick(&self, shot: &EditShot, take: &str, expected_rev: u64) -> Call {
        Call::EditApply {
            project_id: self.project.clone(),
            expected_rev,
            client_op_id: format!("probe-{}-{}", self.epoch, self.next.load(Ordering::Relaxed)),
            op: EditOp::TakePick {
                shot: shot.id.clone(),
                take: take.to_owned(),
            },
        }
    }

    fn edit(&self, a: &Lane<'_>, view: &EditView) -> Result<()> {
        let rev = view.revision;
        let (shot, target) = view
            .shots
            .iter()
            .flat_map(|s| s.takes.iter().map(move |t| (s, t)))
            .filter(|(s, t)| t.registered && t.id != s.pick)
            .max_by_key(|(s, t)| (s.id == a.shot.id, !t.ranges.is_empty()))
            .ok_or_else(|| Error::other("TakePick requires a registered alternate"))?;
        println!("TakePick shot={} {} -> {}", shot.id, shot.pick, target.id);
        // Put a real frame in flight before opening the control stream.
        let first = self.jpeg(a, a.frames[0], HD)?;
        let response = thread::scope(|scope| -> Result<_> {
            let scrub = scope.spawn(|| -> Result<()> {
                first.sample()?;
                for &f in &a.frames[1..] {
                    self.jpeg(a, f, HD)?.sample()?;
                }
                Ok(())
            });
            let response =
                self.request("TakePick while scrubbing", self.pick(shot, &target.id, rev))?;
            scrub.join().map_err(|_| Error::other("scrub panicked"))??;
            Ok(response)
        })?;
        let Response::EditApply { new_rev, .. } = response else {
            return Err(Error::other("expected TakePick acknowledgment"));
        };
        if new_rev <= rev {
            return Err(Error::other("TakePick did not advance revision"));
        }
        let stale = self.send(self.pick(shot, &shot.pick, rev))?;
        let start = stale.start;
        match stale.read()?.response {
            Response::Error { code, .. } if code == "RevisionConflict" => {
                println!("stale {code} RTT={:.2}ms", ms(start.elapsed()));
            }
            other => {
                return Err(Error::other(format!(
                    "expected stale conflict, got {other:?}"
                )));
            }
        }
        let view = self
            .snapshot("after TakePick", Some(rev))?
            .ok_or_else(|| Error::other("expected changed snapshot"))?;
        if view.revision != new_rev
            || !view
                .shots
                .iter()
                .any(|s| s.id == shot.id && s.pick == target.id)
        {
            return Err(Error::other("snapshot did not confirm pick and revision"));
        }
        self.build(new_rev)
    }

    fn build(&self, expected_rev: u64) -> Result<()> {
        let start = Instant::now();
        let Response::EditBuild { job: initial } = self.request(
            "build",
            Call::EditBuild {
                project_id: self.project.clone(),
                expected_rev,
            },
        )?
        else {
            return Err(Error::other("expected build job"));
        };
        let mut progress = None;
        loop {
            let (frame, elapsed) = self
                .send(Call::EditBuildStatus {
                    project_id: self.project.clone(),
                })?
                .finish()?;
            let Response::EditBuildStatus { job } = frame.response else {
                return Err(Error::other("expected build status"));
            };
            if job.id != initial.id || job.revision != expected_rev {
                return Err(Error::other("build job changed"));
            }
            if progress != Some(job.progress) || job.state != 1 {
                println!(
                    "status RTT={:.2}ms state={} progress={}",
                    ms(elapsed),
                    job.state,
                    job.progress
                );
                progress = Some(job.progress);
            }
            match job.state {
                1 if start.elapsed() < Duration::from_secs(600) => {
                    thread::sleep(Duration::from_millis(250))
                }
                1 => return Err(Error::other("build timeout")),
                2 => {
                    println!(
                        "built in {:.2}s hash={}",
                        start.elapsed().as_secs_f64(),
                        job.hash
                    );
                    return Ok(());
                }
                3 => return Err(Error::other(job.error)),
                _ => return Err(Error::other("no active build")),
            }
        }
    }
}

struct Lane<'a> {
    shot: &'a EditShot,
    take: &'a EditTake,
    slot: u8,
    frames: Vec<i32>,
}

fn lanes<'a>(view: &'a EditView, count: usize, shot_filter: Option<&str>) -> Result<[Lane<'a>; 2]> {
    // Loose alternates can supply real pictures even if the project's
    // currently selected take is a placeholder. Skip holes in either source.
    fn available(take: &EditTake) -> impl Iterator<Item = i32> {
        take.ranges
            .iter()
            .flat_map(move |r| r.start.max(take.start)..r.end.min(take.end))
    }
    let candidates = view
        .shots
        .iter()
        .filter(|shot| shot_filter.is_none_or(|s| s == shot.id))
        .flat_map(|shot| shot.takes.iter().map(move |take| (shot, take)))
        .filter(|(_, take)| available(take).next().is_some());
    let (shot, take) = candidates
        .clone()
        .max_by_key(|(s, t)| (available(t).take(count).count(), t.id == s.pick))
        .ok_or_else(|| Error::other("no source frames in snapshot"))?;
    let (other, alt) = candidates
        .filter(|(s, t)| s.id != shot.id || t.id != take.id)
        .max_by_key(|(s, t)| {
            (
                available(t).take(count).count(),
                s.id == shot.id,
                !t.registered,
            )
        })
        .ok_or_else(|| Error::other("dual benchmark requires two takes with frames"))?;
    Ok([
        Lane {
            shot,
            take,
            slot: 0,
            frames: available(take).take(count).collect(),
        },
        Lane {
            shot: other,
            take: alt,
            slot: 1,
            frames: available(alt).take(count).collect(),
        },
    ])
}

struct Sample {
    rtt: Duration,
    bytes: usize,
    width: u32,
    height: u32,
}

fn report(label: &str, start: Instant, mut samples: Vec<Sample>) {
    let seconds = start.elapsed().as_secs_f64();
    let n = samples.len();
    let first = ms(samples[0].rtt);
    let (width, height) = (samples[0].width, samples[0].height);
    let bytes: usize = samples.iter().map(|s| s.bytes).sum();
    samples.sort_unstable_by_key(|s| s.rtt);
    let percentile = |p: usize| ms(samples[(n * p).div_ceil(100) - 1].rtt);
    println!(
        "{label} n={n} bytes={bytes} first_size={width}x{height} RTT first={first:.2}ms p50={:.2}ms p95={:.2}ms FPS={:.2}",
        percentile(50),
        percentile(95),
        n as f64 / seconds
    );
}

fn bench(probe: &Probe, [a, b]: &[Lane<'_>; 2], size: (u32, u32)) -> Result<()> {
    println!("JPEG max={}x{}", size.0, size.1);
    let sweep = |lane: &Lane<'_>, limit: usize| -> Result<Vec<_>> {
        lane.frames
            .iter()
            .take(limit)
            .map(|&f| probe.jpeg(lane, f, size)?.sample())
            .collect()
    };
    let start = Instant::now();
    report("sequential cold", start, sweep(a, a.frames.len())?);
    let start = Instant::now();
    report("sequential warm", start, sweep(a, a.frames.len())?);
    // Prime the other take separately so the dual run compares warmed slots.
    let start = Instant::now();
    report("second take cold", start, sweep(b, b.frames.len())?);
    let start = Instant::now();
    let pairs = a.frames.len().min(b.frames.len());
    let samples = thread::scope(|scope| -> Result<_> {
        let other = scope.spawn(|| sweep(b, pairs));
        let mut samples = sweep(a, pairs)?;
        samples.extend(
            other
                .join()
                .map_err(|_| Error::other("second lane panicked"))??,
        );
        Ok(samples)
    })?;
    let elapsed = start.elapsed().as_secs_f64();
    report("dual warm aggregate", start, samples);
    println!(
        "dual pairs={pairs} mean={:.2}ms pair_FPS={:.2}",
        elapsed * 1000.0 / pairs as f64,
        pairs as f64 / elapsed
    );
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut positional = vec![];
    let mut disposable = false;
    let mut shot = None;
    let mut count = 24;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--disposable" => disposable = true,
            "--shot" => shot = Some(args.next().ok_or_else(|| Error::other("missing shot id"))?),
            "--frames" => {
                count = args
                    .next()
                    .and_then(|s| s.parse().ok())
                    .filter(|n| (1..=1024).contains(n))
                    .ok_or_else(|| Error::other("--frames requires 1..1024"))?
            }
            "--help" | "-h" => {
                println!("{USAGE}");
                return Ok(());
            }
            _ if !arg.starts_with('-') && !arg.is_empty() && positional.len() < 2 => {
                positional.push(arg)
            }
            _ => return Err(Error::other(USAGE)),
        }
    }
    if disposable && positional.len() != 2 {
        return Err(Error::other(USAGE));
    }
    let probe = Probe {
        root: ba_protocol::platform::runtime_dir(),
        peer: positional.first().cloned(),
        project: positional.get(1).cloned().unwrap_or_default(),
        next: AtomicU32::new(1),
        epoch: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(Error::other)?
            .as_nanos() as u64,
    };
    if probe.peer.is_none() {
        let Response::EditPeers { peers } = probe.request("peers", Call::EditPeers {})? else {
            return Err(Error::other("expected peer labels"));
        };
        for peer in peers {
            println!("{peer}");
        }
        return Ok(());
    }
    let Response::EditListProjects { projects } =
        probe.request("list", Call::EditListProjects {})?
    else {
        return Err(Error::other("expected project list"));
    };
    for p in &projects {
        println!(
            "{} editable={} {}",
            p.project_id, p.editable, p.display_name
        );
    }
    if probe.project.is_empty() {
        return Ok(());
    }
    let project = projects
        .iter()
        .find(|p| p.project_id == probe.project)
        .ok_or_else(|| Error::other("project ID not listed by peer"))?;
    if disposable && !project.editable {
        return Err(Error::other("project is not editable"));
    }
    let view = probe
        .snapshot("cold snapshot", None)?
        .ok_or_else(|| Error::other("missing snapshot"))?;
    println!("revision={} shots={}", view.revision, view.shots.len());
    if probe
        .snapshot("NotModified", Some(view.revision))?
        .is_some()
    {
        return Err(Error::other("expected NotModified"));
    }
    let pair = lanes(&view, count, shot.as_deref())?;
    for lane in &pair {
        println!(
            "slot={} shot={} take={} registered={} frames={}",
            lane.slot,
            lane.shot.id,
            lane.take.id,
            lane.take.registered,
            lane.frames.len()
        );
    }
    for size in [HD, (960, 540)] {
        bench(&probe, &pair, size)?;
    }
    if disposable {
        probe.edit(&pair[0], &view)?;
    }
    Ok(())
}
