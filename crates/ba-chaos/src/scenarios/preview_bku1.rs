//! H2 (`preview_bku1_chaos`): fast preview resilience across `BKU1`
//! `RenderFrame` (0x10) and `RenderSequence` (0x1a) for `engine=0` (Cycles),
//! `engine=2` (Workbench), and `engine=3` (Wireframe) in both PNG and
//! scene-linear OPEN_EXR, plus `ba run --preset workbench|wireframe` and Blood
//! `Film.engine`. Injects worker disconnect/restart and Home broker restart
//! during a mixed concurrent `BKU1` storm, asserting strict per-engine cache
//! isolation, sub-second warm preview latency, and zero crashes.

use crate::{
    Harness, Profile, process,
    scenarios::{verify, watch},
    workloads,
};
use anyhow::{Context, Result, bail, ensure};
use ba_ui_rpc::binary::{self, Call, Frame, Response};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::BufReader,
    path::{Path, PathBuf},
    process::Stdio,
    sync::{
        Arc,
        atomic::{AtomicU32, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

const SESSION: &str = "chaos-preview";
const ENGINE_CYCLES: u8 = 0;
const ENGINE_WORKBENCH: u8 = 2;
const ENGINE_WIREFRAME: u8 = 3;
const FMT_PNG: u8 = 0;
const FMT_EXR: u8 = 1;

struct SessionGuard<'a> {
    h: &'a Harness,
    stopped: bool,
}

impl SessionGuard<'_> {
    fn stop(&mut self) -> Result<()> {
        if !self.stopped {
            process::stop_session(self.h, SESSION)?;
            self.stopped = true;
        }
        Ok(())
    }
}

impl Drop for SessionGuard<'_> {
    fn drop(&mut self) {
        if !self.stopped {
            let _ = process::stop_session(self.h, SESSION);
        }
    }
}

fn bku1_call(rt: &Path, id: u32, call: &Call, timeout: Duration) -> Result<Response> {
    let stream = binary::connect(rt, None, id, call).context("BKU1 connect")?;
    stream.set_read_timeout(Some(timeout))?;
    let mut reader = BufReader::new(stream);
    loop {
        let frame = Frame::read(&mut reader, id).context("BKU1 read frame")?;
        if !matches!(frame.response, Response::Heartbeat {}) {
            return Ok(frame.response);
        }
    }
}

fn run_ba_store(
    h: &Harness,
    cwd: &Path,
    store: &Path,
    args: &[&str],
    label: &str,
) -> Result<String> {
    h.check()?;
    let mut cmd = process::isolated(h, &h.cfg.home.ba_bin);
    cmd.current_dir(cwd)
        .env("BAKU_FRAME_STORE", store)
        .args(args);
    process::capture_diag(&mut cmd, h.deadline).with_context(|| label.to_owned())
}

fn verify_rendered(path: &Path, engine: u8, fmt: u8, dims: (u32, u32)) -> Result<String> {
    match fmt {
        FMT_PNG => verify::verify_png(path, Some(dims), true),
        FMT_EXR => {
            // Single-layer Cycles OPEN_EXR writes flat RGBA; Workbench/Wireframe
            // preview OPEN_EXR writes scene-linear `beauty.{R,G,B,A}`.
            let channels: &[&str] = if engine == ENGINE_CYCLES {
                &["A", "B", "G", "R"]
            } else {
                &["beauty.A", "beauty.B", "beauty.G", "beauty.R"]
            };
            Ok(verify::verify_exr_channels(path, dims, channels, false)?.1)
        }
        other => bail!("unexpected BKU1 file_format {other}"),
    }
}

fn restart_home_broker(h: &Harness) -> Result<f64> {
    let start = Instant::now();
    process::stop_broker(&h.rt, "KILL")?;
    if let Some(mut old) = h.resumed.borrow_mut().take() {
        let _ = old.kill();
        let _ = old.wait();
    }
    let daemon = crate::lan::resolve_local_daemon(&h.cfg.home.ba_bin);
    *h.resumed.borrow_mut() = Some(
        process::isolated(h, daemon.to_str().context("daemon path")?)
            .args(["--farm-home", "--resume"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .context("restart Home broker")?,
    );
    while h.home_fds().is_err() {
        ensure!(
            h.resumed
                .borrow_mut()
                .as_mut()
                .unwrap()
                .try_wait()?
                .is_none(),
            "Home broker restart exited early"
        );
        h.pause(Duration::from_millis(80))?;
    }
    Ok(start.elapsed().as_secs_f64())
}

pub fn run(h: &Harness) -> Result<Value> {
    let started = Instant::now();
    let (width, height, frames, storm_threads, rounds) = match h.cfg.run.profile {
        Profile::Quick => (128u32, 96u32, 4u32, 6usize, 3usize),
        Profile::Standard => (256u32, 192u32, 6u32, 8usize, 5usize),
        Profile::Nightmare => (384u32, 288u32, 8u32, 12usize, 6usize),
    };
    let dims = (width, height);
    let work = h.root.join("h2-preview-bku1");
    let store = work.join("frame-store");
    fs::create_dir_all(&store)?;

    let mut guard = SessionGuard { h, stopped: false };

    // 1. Blood `Film.engine` (WORKBENCH + WIREFRAME, PNG + EXR) on the session.
    let film_script = work.join("preview_film.blood");
    fs::write(
        &film_script,
        workloads::preview_scene_blood(frames, width, height, true),
    )?;
    run_ba_store(
        h,
        &work,
        &store,
        &[
            "--session",
            SESSION,
            "run",
            film_script.to_str().context("film_script path")?,
            "--no-qa",
        ],
        "ba run preview_film.blood (Film.engine)",
    )?;
    let film_wb_png = verify::verify_png(&work.join("film_wb.png"), Some(dims), true)?;
    let film_wf_png = verify::verify_png(&work.join("film_wf.png"), Some(dims), true)?;
    ensure!(
        film_wb_png != film_wf_png,
        "Film.engine WORKBENCH and WIREFRAME PNGs were identical"
    );
    let (_, film_wb_exr) = verify::verify_beauty_exr(&work.join("film_wb.exr"), dims, false)?;
    let (_, film_wf_exr) = verify::verify_beauty_exr(&work.join("film_wf.exr"), dims, false)?;
    ensure!(
        film_wb_exr != film_wf_exr,
        "Film.engine WORKBENCH and WIREFRAME EXRs were identical"
    );

    // 2. `ba run --preset workbench|wireframe` CLI flags.
    let scene_script = work.join("preview_scene.blood");
    fs::write(
        &scene_script,
        workloads::preview_scene_blood(frames, width, height, false),
    )?;
    let size_arg = format!("{width}x{height}");
    for (preset, out_name) in [
        ("workbench", "preset_wb.png"),
        ("wireframe", "preset_wf.png"),
    ] {
        run_ba_store(
            h,
            &work,
            &store,
            &["--session", SESSION, "session.reset"],
            "session.reset before --preset",
        )?;
        run_ba_store(
            h,
            &work,
            &store,
            &[
                "--session",
                SESSION,
                "run",
                scene_script.to_str().context("scene_script path")?,
                "--preset",
                preset,
                "--render",
                out_name,
                "--size",
                &size_arg,
                "--no-qa",
            ],
            &format!("ba run --preset {preset}"),
        )?;
    }
    let preset_wb_sha = verify::verify_png(&work.join("preset_wb.png"), Some(dims), true)?;
    let preset_wf_sha = verify::verify_png(&work.join("preset_wf.png"), Some(dims), true)?;
    ensure!(
        preset_wb_sha != preset_wf_sha,
        "--preset workbench and wireframe PNGs were identical"
    );

    // 3. Query BKU1 0x0f SessionInfo and measure warm sub-second preview latency.
    let next_id = Arc::new(AtomicU32::new(100));
    let alloc = || next_id.fetch_add(1, Ordering::Relaxed);
    let rpc_timeout = Duration::from_secs(60);

    let (pid0, gen0, scene_name) = match bku1_call(
        &h.rt,
        alloc(),
        &Call::SessionInfo {
            session: SESSION.into(),
            want_digest: false,
            camera: None,
        },
        rpc_timeout,
    )? {
        Response::SessionInfo {
            pid,
            producer_generation,
            scene,
            ..
        } => (pid, producer_generation, scene),
        other => bail!("expected BKU1 SessionInfo, got {other:?}"),
    };

    let mut preview_latency_ms = BTreeMap::new();
    for engine in [ENGINE_WORKBENCH, ENGINE_WIREFRAME] {
        // Warm-up call (first call may initialize wgpu/mesh cache).
        let warm_path = work.join(format!("warm_e{engine}.png"));
        let _ = bku1_call(
            &h.rt,
            alloc(),
            &Call::RenderFrame {
                session: SESSION.into(),
                frame: 1,
                width,
                height,
                percentage: 100,
                samples: 1,
                engine,
                device: 0, // AUTO (wgpu with parallel CPU fallback)
                file_format: FMT_PNG,
                film_transparent: false,
                camera: Some("Camera".into()),
                scene: Some(scene_name.clone()),
                passes: vec![],
                path: Some(warm_path.to_string_lossy().into_owned()),
                use_cache: false,
            },
            rpc_timeout,
        )?;
        for (fmt, ext) in [(FMT_PNG, "png"), (FMT_EXR, "exr")] {
            let dst = work.join(format!("timed_e{engine}.{ext}"));
            let t0 = Instant::now();
            let resp = bku1_call(
                &h.rt,
                alloc(),
                &Call::RenderFrame {
                    session: SESSION.into(),
                    frame: 2,
                    width,
                    height,
                    percentage: 100,
                    samples: 1,
                    engine,
                    device: 0,
                    file_format: fmt,
                    film_transparent: false,
                    camera: Some("Camera".into()),
                    scene: Some(scene_name.clone()),
                    passes: vec![],
                    path: Some(dst.to_string_lossy().into_owned()),
                    use_cache: false,
                },
                rpc_timeout,
            )?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            match resp {
                Response::RenderFrame {
                    bytes,
                    cached,
                    producer_generation,
                    ..
                } => {
                    ensure!(bytes > 0 && !cached, "unexpected uncached RenderFrame reply");
                    ensure!(producer_generation == gen0, "producer_generation drifted");
                    verify_rendered(&dst, engine, fmt, dims)?;
                }
                other => bail!("expected RenderFrame(e={engine}, fmt={fmt}), got {other:?}"),
            }
            ensure!(
                ms < 1000.0,
                "warm BKU1 preview engine={engine} fmt={ext} exceeded 1s: {ms:.1} ms"
            );
            preview_latency_ms.insert(format!("e{engine}_{ext}"), ms);
        }
    }

    // 4. Strict cache isolation across engine=0 (Cycles), 2 (Workbench), 3 (Wireframe)
    //    for both RenderFrame (path=None) and RenderSequence, PNG and EXR.
    let cycles_device = if h.cfg.home.device == "CPU" { 1u8 } else { 0u8 };
    let mut baseline_frame_sha: BTreeMap<(u8, u8), String> = BTreeMap::new();
    let mut seq_digests: BTreeMap<String, String> = BTreeMap::new();
    for fmt in [FMT_PNG, FMT_EXR] {
        let mut paths = BTreeSet::new();
        let mut hashes = BTreeSet::new();
        let mut digests = BTreeSet::new();
        for engine in [ENGINE_CYCLES, ENGINE_WORKBENCH, ENGINE_WIREFRAME] {
            let dev = if engine == ENGINE_CYCLES {
                cycles_device
            } else {
                1 // CPU for deterministic repeat check
            };
            for expect_cached in [false, true] {
                let resp = bku1_call(
                    &h.rt,
                    alloc(),
                    &Call::RenderFrame {
                        session: SESSION.into(),
                        frame: 1,
                        width,
                        height,
                        percentage: 100,
                        samples: 2,
                        engine,
                        device: dev,
                        file_format: fmt,
                        film_transparent: false,
                        camera: Some("Camera".into()),
                        scene: Some(scene_name.clone()),
                        passes: vec![],
                        path: None,
                        use_cache: true,
                    },
                    rpc_timeout,
                )?;
                match resp {
                    Response::RenderFrame {
                        path,
                        bytes,
                        cached,
                        producer_generation,
                        ..
                    } => {
                        ensure!(bytes > 0, "empty cached RenderFrame");
                        ensure!(producer_generation == gen0, "producer_generation drifted");
                        ensure!(
                            cached == expect_cached,
                            "cache isolation mismatch for engine={engine} fmt={fmt}: got cached={cached}, expected {expect_cached}"
                        );
                        let sha = verify_rendered(Path::new(&path), engine, fmt, dims)?;
                        if !expect_cached {
                            ensure!(
                                paths.insert(path.clone()),
                                "cache path collision for engine={engine} fmt={fmt}: {path}"
                            );
                            ensure!(
                                hashes.insert(sha.clone()),
                                "cache content collision for engine={engine} fmt={fmt}"
                            );
                            baseline_frame_sha.insert((engine, fmt), sha);
                        } else {
                            ensure!(
                                baseline_frame_sha.get(&(engine, fmt)) == Some(&sha),
                                "cached repeat SHA changed for engine={engine} fmt={fmt}"
                            );
                        }
                    }
                    other => bail!("expected RenderFrame(e={engine}, fmt={fmt}), got {other:?}"),
                }
            }

            // RenderSequence cache isolation on frames [2, 3].
            let seq_dir = work.join(format!("seq_e{engine}_f{fmt}"));
            let mut first_digest = String::new();
            for expect_cached in [false, true] {
                let resp = bku1_call(
                    &h.rt,
                    alloc(),
                    &Call::RenderSequence {
                        session: SESSION.into(),
                        start: None,
                        end: None,
                        step: None,
                        frames: vec![2, 3],
                        width,
                        height,
                        percentage: 100,
                        samples: 2,
                        engine,
                        device: dev,
                        file_format: fmt,
                        film_transparent: false,
                        camera: Some("Camera".into()),
                        scene: Some(scene_name.clone()),
                        passes: vec![],
                        output_dir: Some(seq_dir.to_string_lossy().into_owned()),
                        use_cache: true,
                    },
                    rpc_timeout,
                )?;
                match resp {
                    Response::RenderSequence {
                        sequence_digest,
                        cached_count,
                        rendered_count,
                        frames: out_frames,
                        ..
                    } => {
                        ensure!(sequence_digest.len() == 64, "invalid sequence_digest");
                        ensure!(out_frames.len() == 2, "expected 2 sequence frames");
                        if expect_cached {
                            ensure!(
                                (cached_count, rendered_count) == (2, 0),
                                "expected (2,0) cache hit for e={engine} fmt={fmt}, got ({cached_count},{rendered_count})"
                            );
                            ensure!(sequence_digest == first_digest, "sequence_digest changed");
                        } else {
                            ensure!(
                                (cached_count, rendered_count) == (0, 2),
                                "expected (0,2) cache miss for e={engine} fmt={fmt}, got ({cached_count},{rendered_count})"
                            );
                            ensure!(
                                digests.insert(sequence_digest.clone()),
                                "sequence_digest collision across engines for fmt={fmt}"
                            );
                            first_digest = sequence_digest.clone();
                            seq_digests.insert(format!("e{engine}_f{fmt}"), sequence_digest);
                        }
                        for rf in &out_frames {
                            verify_rendered(Path::new(&rf.path), engine, fmt, dims)?;
                        }
                    }
                    other => bail!("expected RenderSequence(e={engine}, fmt={fmt}), got {other:?}"),
                }
            }
        }
    }

    // 5. Mixed concurrent BKU1 storm while injecting worker disconnect + Home broker restart.
    let storm_dir = work.join("storm");
    fs::create_dir_all(&storm_dir)?;
    let engines = [ENGINE_WORKBENCH, ENGINE_WIREFRAME, ENGINE_CYCLES];
    let mut handles = Vec::with_capacity(storm_threads);
    for tid in 0..storm_threads {
        let rt: PathBuf = h.rt.clone();
        let dir = storm_dir.clone();
        let ids = Arc::clone(&next_id);
        let scene = scene_name.clone();
        handles.push(thread::spawn(move || -> Result<usize> {
            let mut completed = 0usize;
            for r in 0..rounds {
                let engine = engines[(tid + r) % engines.len()];
                let fmt = if (tid + r).is_multiple_of(2) {
                    FMT_PNG
                } else {
                    FMT_EXR
                };
                let ext = if fmt == FMT_PNG { "png" } else { "exr" };
                let dev = if engine == ENGINE_CYCLES {
                    cycles_device
                } else {
                    1
                };
                let id = ids.fetch_add(1, Ordering::Relaxed);
                if r % 3 == 2 {
                    let out_dir = dir.join(format!("t{tid}_r{r}_e{engine}"));
                    let resp = bku1_call(
                        &rt,
                        id,
                        &Call::RenderSequence {
                            session: SESSION.into(),
                            start: None,
                            end: None,
                            step: None,
                            frames: vec![1, 2],
                            width,
                            height,
                            percentage: 100,
                            samples: 2,
                            engine,
                            device: dev,
                            file_format: fmt,
                            film_transparent: false,
                            camera: Some("Camera".into()),
                            scene: Some(scene.clone()),
                            passes: vec![],
                            output_dir: Some(out_dir.to_string_lossy().into_owned()),
                            use_cache: true,
                        },
                        Duration::from_secs(90),
                    )?;
                    match resp {
                        Response::RenderSequence { frames: out, .. } => {
                            ensure!(out.len() == 2, "storm sequence frame count");
                            for rf in &out {
                                verify_rendered(Path::new(&rf.path), engine, fmt, dims)?;
                            }
                        }
                        other => bail!("storm RenderSequence t{tid} r{r}: {other:?}"),
                    }
                } else {
                    let use_cache = r % 2 == 0;
                    let frame = ((tid + r) as i32 % frames as i32) + 1;
                    let dst = dir.join(format!("t{tid}_r{r}_e{engine}.{ext}"));
                    let resp = bku1_call(
                        &rt,
                        id,
                        &Call::RenderFrame {
                            session: SESSION.into(),
                            frame,
                            width,
                            height,
                            percentage: 100,
                            samples: 2,
                            engine,
                            device: dev,
                            file_format: fmt,
                            film_transparent: false,
                            camera: Some("Camera".into()),
                            scene: Some(scene.clone()),
                            passes: vec![],
                            path: Some(dst.to_string_lossy().into_owned()),
                            use_cache,
                        },
                        Duration::from_secs(90),
                    )?;
                    match resp {
                        Response::RenderFrame { bytes, .. } => {
                            ensure!(bytes > 0, "storm RenderFrame empty");
                            verify_rendered(&dst, engine, fmt, dims)?;
                        }
                        other => bail!("storm RenderFrame t{tid} r{r}: {other:?}"),
                    }
                }
                completed += 1;
            }
            Ok(completed)
        }));
    }

    // Inject worker disconnect/restart and Home broker restart concurrently.
    let mut disconnected_lane = None;
    if let Some(lane) = h.workers.first() {
        lane.signal("KILL")?;
        lane.restart()?;
        disconnected_lane = Some(lane.worker.name.clone());
    }
    let home_restart_s = if h.home_fds().is_ok() {
        Some(restart_home_broker(h)?)
    } else {
        None
    };

    let mut storm_completed = 0usize;
    for handle in handles {
        storm_completed += handle
            .join()
            .map_err(|_| anyhow::anyhow!("BKU1 storm worker thread panicked"))??;
    }

    // 6. Verify session daemon survived (same PID) and cached frames were not poisoned.
    match bku1_call(
        &h.rt,
        alloc(),
        &Call::SessionInfo {
            session: SESSION.into(),
            want_digest: false,
            camera: None,
        },
        rpc_timeout,
    )? {
        Response::SessionInfo {
            pid,
            producer_generation,
            ..
        } => {
            ensure!(pid == pid0, "preview session daemon crashed ({pid0} -> {pid})");
            ensure!(producer_generation == gen0, "producer_generation changed");
        }
        other => bail!("post-storm SessionInfo failed: {other:?}"),
    }

    for (&(engine, fmt), expected_sha) in &baseline_frame_sha {
        let dev = if engine == ENGINE_CYCLES {
            cycles_device
        } else {
            1
        };
        let resp = bku1_call(
            &h.rt,
            alloc(),
            &Call::RenderFrame {
                session: SESSION.into(),
                frame: 1,
                width,
                height,
                percentage: 100,
                samples: 2,
                engine,
                device: dev,
                file_format: fmt,
                film_transparent: false,
                camera: Some("Camera".into()),
                scene: Some(scene_name.clone()),
                passes: vec![],
                path: None,
                use_cache: true,
            },
            rpc_timeout,
        )?;
        match resp {
            Response::RenderFrame { path, cached, .. } => {
                ensure!(
                    cached,
                    "post-storm cache entry evicted/missed for e={engine} fmt={fmt}"
                );
                let got = verify_rendered(Path::new(&path), engine, fmt, dims)?;
                ensure!(
                    &got == expected_sha,
                    "post-storm cache poisoning detected for e={engine} fmt={fmt}"
                );
            }
            other => bail!("post-storm RenderFrame(e={engine}, fmt={fmt}): {other:?}"),
        }
    }

    if !h.workers.is_empty() {
        h.ready()?;
    }
    if home_restart_s.is_some() {
        let _snap = watch::subscribe(h)?
            .next()
            .context("no fresh BKU1 FarmWatch snapshot after Home restart")??;
    }

    guard.stop()?;
    ensure!(
        !process::session_locked(&h.rt, SESSION)?,
        "session {SESSION} lock remained held after stop"
    );

    Ok(json!({
        "width": width,
        "height": height,
        "film_engine_distinct": true,
        "preset_cli_distinct": true,
        "preview_latency_ms": preview_latency_ms,
        "isolated_frame_keys": baseline_frame_sha.len(),
        "sequence_digests": seq_digests,
        "storm_requests": storm_completed,
        "disconnected_lane": disconnected_lane,
        "home_restart_s": home_restart_s,
        "daemon_pid_preserved": true,
        "elapsed_s": started.elapsed().as_secs_f64(),
    }))
}