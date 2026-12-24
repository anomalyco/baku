//! Drive the real author, frame codec, renderer connection and exact scene
//! exporter on CPU. Only the process on the other side of the socket is fake.
use super::*;
use ba_commands::handlers::render::{ENCODE_STAGE, ENCODED_STAGE};
use std::sync::atomic::AtomicBool;

fn next(s: &mut Stream) -> Request {
    read_frame(s).unwrap().unwrap()
}
fn ready(s: &mut Stream) {
    write_frame(s, &Message::Ready(json!({"enabled":true}))).unwrap()
}
/// One frame from the renderer. Waiting first only turns a broken heartbeat
/// policy into a failed test instead of a hung gate: nothing measures the wait
/// and nothing asserts its duration.
fn frame(s: &mut Stream) -> Message {
    const WAIT_MS: i32 = 60_000;
    assert!(readable(s, WAIT_MS).unwrap(), "renderer went silent");
    read_frame(s).unwrap().unwrap()
}
/// A lane with a request in flight that makes no progress sends nothing but
/// heartbeats, so waiting for one is waiting for a frame that must arrive.
fn heartbeat(s: &mut Stream) {
    assert!(matches!(frame(s), Message::Heartbeat))
}
/// The next frame that answers, skipping the heartbeats before it.
fn answer(s: &mut Stream) -> Message {
    loop {
        match frame(s) {
            Message::Heartbeat => continue,
            msg => return msg,
        }
    }
}

fn peer() {
    let mut s = inherited().unwrap();
    assert!(matches!(next(&mut s), Request::Reserve));
    ready(&mut s);
    let Request::Execute(task, _) = next(&mut s) else {
        panic!("expected exact scene")
    };
    let Scene::Exact { digest, .. } = task.scene else {
        panic!("expected exact scene");
    };
    let path = task.scratch.join(".render.blend");
    assert_eq!(staged_digest(&path).unwrap(), digest);
    let mut file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    std::io::Write::write_all(&mut file, b"corrupt").unwrap();
    assert_ne!(staged_digest(&path).unwrap(), digest);
    // A cached frame precedes the remaining write. The private plan
    // must not appear as an answer or as an extra public progress event.
    write_frame(
        &mut s,
        &Message::Progress(
            ProgressEvent::new(
                "local",
                5,
                1,
                2,
                ba_commands::handlers::render::CACHE_HIT_STAGE,
            ),
            None,
        ),
    )
    .unwrap();
    write_frame(&mut s, &Message::FramePlan(vec![2])).unwrap();
    write_frame(
        &mut s,
        &Message::Progress(
            ProgressEvent {
                job_id: "local".into(),
                frame: 2,
                frames_done: 2,
                total_frames: 2,
                progress: 1.,
                stage: "render".into(),
            },
            None,
        ),
    )
    .unwrap();
    let invalid = CommandError::new(ErrorCode::ValidationError, "bad camera");
    write_frame(
        &mut s,
        &Message::Rejected(invalid.to_body(), json!({"enabled":true})),
    )
    .unwrap();
    // The caller is still inside the operation's enclosing command.
    assert!(matches!(next(&mut s), Request::Idle));
    assert!(matches!(next(&mut s), Request::Reserve));
    ready(&mut s);
    let Request::Execute(task, _) = next(&mut s) else {
        panic!("expected reusable lane")
    };
    assert!(matches!(task.scene, Scene::Exact { .. }));
    std::thread::sleep(Duration::from_millis(5));
    write_frame(
        &mut s,
        &Message::Done(
            json!({"device":"fake","elapsed_ms":4.0,"queue_wait_ms":1.0,
            "gpu_wait_ms":1.0,"eval_ms":1.0,"exec_ms":2.0}),
            json!({"enabled":true}),
        ),
    )
    .unwrap();
    assert!(matches!(next(&mut s), Request::Idle));
    assert!(matches!(next(&mut s), Request::Reserve));
    ready(&mut s);
    assert!(matches!(next(&mut s), Request::Execute(..)));
    let prefix = task.scratch.join("limited");
    let _held = ba_supervisor::Permit::acquire_with_prefix(1, &prefix).unwrap();
    let refused = ba_supervisor::Permit::acquire_until(1, &prefix, Instant::now()).unwrap_err();
    write_frame(&mut s, &Message::Failed(admission_error(refused).to_body())).unwrap();
    assert!(matches!(next(&mut s), Request::Idle));
    // Unexpected out-of-order answer: the author must discard this connection.
    assert!(matches!(next(&mut s), Request::Reserve));
    write_frame(&mut s, &Message::NeedBase).unwrap();
}

#[test]
fn resync_progress_rejection_and_capacity_cross_the_private_protocol() {
    use ba_commands::render_executor;
    // This entry exists only in the unit-test binary, never in ba-daemon.
    if std::env::var_os("RENDER_PROTOCOL_PEER").is_some() {
        return peer();
    }
    const NAME: &str = "resync_progress_rejection_and_capacity_cross_the_private_protocol";
    // Other daemon unit tests deliberately set process-wide STOPPING.
    // Give the real Blender author its own process just like production.
    if std::env::var_os("RENDER_PROTOCOL_AUTHOR").is_none() {
        let status = Command::new(std::env::current_exe().unwrap())
            .env("RENDER_PROTOCOL_AUTHOR", "1")
            .arg(NAME)
            .arg("--nocapture")
            .status()
            .unwrap();
        assert!(status.success(), "renderer protocol author: {status}");
        return;
    }
    let mut eng = NativeEngine::new().unwrap();
    eng.file_reset(32, 32, 1, 24).unwrap();
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.env("RENDER_PROTOCOL_PEER", "1")
        .arg(NAME)
        .arg("--nocapture")
        .stdout(Stdio::null());
    let lane = Lane::spawn(cmd, None).unwrap();
    let mut local = Local::new(&Default::default());
    local.lane = Some(lane);
    render_executor::install(Some(Box::new(local)));
    let mut state = SessionState::new("protocol");
    let cfg = &mut BaConfig::default();
    let specs = SpecRegistry::load_all();
    let handlers = HandlerRegistry::new();
    let progress = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen = progress.clone();
    let job = Arc::new(jobs::JobScope::new(
        "author",
        Arc::new(AtomicBool::new(false)),
        move |e| {
            seen.lock()
                .unwrap()
                .push((e.stage, e.frame, e.frames_done, e.total_frames));
        },
    ));
    let mut run = |state: &mut SessionState, cfg: &mut BaConfig| {
        handlers.dispatch(
            "render.frame",
            &json!({"engine":"BLENDER_EEVEE"}),
            &mut eng,
            state,
            cfg,
            &specs,
        )
    };
    let err = jobs::with_job_scope(job, || run(&mut state, cfg)).unwrap_err();
    assert_eq!(err.code, ErrorCode::ValidationError, "{err:?}");
    assert_eq!(
        *progress.lock().unwrap(),
        [("cache_hit".into(), 5, 1, 2), ("render".into(), 2, 2, 2)]
    );
    assert!(!state.scratch_dir.join(".render.blend").exists());
    let receipt = run(&mut state, cfg).unwrap();
    assert_eq!(receipt["device"], "fake");
    assert_eq!(receipt["queue_wait_ms"], 1.0);
    assert_eq!(receipt["exec_ms"], 2.0);
    let elapsed = receipt["elapsed_ms"].as_f64().unwrap();
    assert!((elapsed - receipt["eval_ms"].as_f64().unwrap() - 3.0).abs() < 0.01);
    let err = run(&mut state, cfg).unwrap_err();
    assert_eq!(err.code, ErrorCode::SessionCapacity, "{err:?}");
    assert!(err.code.is_retryable());
    assert!(
        render_executor::probe(cfg)
            .unwrap_err()
            .message
            .contains("unexpected reservation")
    );
    assert!(gpu::state(true, false)["worker_pid"].is_null());
    render_executor::install(None);
}

/// A live lane is silent from Blender's side while it reserves, waits behind
/// another render or works on one long sample. Drive the real writer and the
/// real reader over the private socket through each of those states, then
/// prove that genuine silence is what the reader gives up on. No sleep and no
/// wall-clock assertion: every wait is for a frame that must arrive, and the
/// limit is dropped to zero only once the peer is known to have stopped.
#[test]
fn a_live_but_silent_render_is_not_a_hung_connection() {
    const NAME: &str = "a_live_but_silent_render_is_not_a_hung_connection";
    // Prompt heartbeats, so a wait is short; nothing asserts on their timing.
    const INTERVAL: Duration = Duration::from_millis(1);
    match std::env::var("RENDER_TEST_ROLE").as_deref() {
        Ok("peer") => {
            let mut s = inherited().unwrap();
            let (out, writer) =
                Output::start(&s, Arc::new(AtomicBool::new(false)), INTERVAL).unwrap();
            // Reserving, before any answer: the writer is active from startup.
            assert!(matches!(next(&mut s), Request::Reserve));
            // The author sends its next request only after a heartbeat, so
            // nothing may be written in between.
            assert!(matches!(next(&mut s), Request::Reserve));
            out.send(Message::Ready(json!({"enabled":true}))).unwrap();
            // One long sample on that request, with no renderer progress.
            out.working().unwrap();
            assert!(matches!(next(&mut s), Request::Reserve));
            // Queued behind another render: the position does not change.
            out.send(Message::Progress(
                ProgressEvent {
                    job_id: "job".into(),
                    frame: 0,
                    frames_done: 0,
                    total_frames: 1,
                    progress: 0.,
                    stage: "gpu_wait".into(),
                },
                Some(json!({"position":1})),
            ))
            .unwrap();
            assert!(matches!(next(&mut s), Request::Reserve));
            out.send(Message::Done(
                json!({"device":"fake"}),
                json!({"enabled":true}),
            ))
            .unwrap();
            // Stop heartbeating but keep the connection open: silence, not exit.
            drop(writer);
            let _: Result<Option<Request>, _> = read_frame(&mut s);
        }
        Ok("author") => {
            let mut peer = Command::new(std::env::current_exe().unwrap());
            peer.arg(NAME)
                .env("RENDER_TEST_ROLE", "peer")
                .stdout(Stdio::null());
            let mut lane = Lane::spawn(peer, None).unwrap();
            // Reserved but unanswered: only a heartbeat may arrive.
            write_frame(&mut lane.socket, &Request::Reserve).unwrap();
            heartbeat(&mut lane.socket);
            write_frame(&mut lane.socket, &Request::Reserve).unwrap();
            assert!(matches!(lane.receive(None), Ok(Message::Ready(_))));
            // Working on a long frame, with no progress of its own.
            heartbeat(&mut lane.socket);
            write_frame(&mut lane.socket, &Request::Reserve).unwrap();
            // Queued: an unchanged position, still no progress.
            assert!(matches!(answer(&mut lane.socket), Message::Progress(..)));
            heartbeat(&mut lane.socket);
            write_frame(&mut lane.socket, &Request::Reserve).unwrap();
            assert!(matches!(lane.receive(None), Ok(Message::Done(..))));
            // The peer never writes again, so a zero limit is already exceeded
            // by the silence on the wire; no clock is involved.
            lane.timeout = Duration::ZERO;
            assert!(matches!(lane.receive(None), Err(e) if e.code == ErrorCode::Timeout));
        }
        _ => {
            let status = Command::new(std::env::current_exe().unwrap())
                .arg(NAME)
                .env("RENDER_TEST_ROLE", "author")
                .arg("--nocapture")
                .status()
                .unwrap();
            assert!(status.success());
        }
    }
}

// --- The stall deadline -------------------------------------------------------------------
//
// The author counts heartbeats instead of seconds (`Clock::Beats`, one second each) and the
// fake renderer writes every frame itself, so a stall is a number of frames on the wire: no
// sleep, no wall-clock assertion. config.render_stall_secs = 2 makes the floor 2 beats between
// frames; nothing before the first frame is timed.
const STALL_ROLE: &str = "RENDER_STALL_ROLE";
/// Heartbeats a stalled peer sends before it gives up and answers anyway: without a deadline
/// the render then succeeds, which fails the test instead of hanging it.
const GIVE_UP: u32 = 1000;

fn written(frame: i32, done: i32) -> Message {
    written_of(frame, done, 9)
}
fn written_of(frame: i32, done: i32, total: i32) -> Message {
    Message::Progress(
        ProgressEvent {
            job_id: "local".into(),
            frame,
            frames_done: done,
            total_frames: total,
            progress: done as f32 / 9.,
            stage: "render".into(),
        },
        None,
    )
}
fn admission(queued: bool) -> Message {
    Message::Progress(
        ProgressEvent {
            job_id: "local".into(),
            frame: 0,
            frames_done: 0,
            total_frames: 9,
            progress: 0.,
            stage: if queued { "gpu_wait" } else { "running" }.into(),
        },
        queued.then(|| json!({"position":1})),
    )
}
/// Progress that is not a frame: the stats and encode steps after the last one.
fn step(stage: &str) -> Message {
    Message::Progress(
        ProgressEvent {
            job_id: "local".into(),
            frame: 9,
            frames_done: 3,
            total_frames: 3,
            progress: 1.,
            stage: stage.into(),
        },
        None,
    )
}
/// Frames 7 to 9 of a three-frame render, a beat apart.
fn last_frames(s: &mut Stream) {
    for frame in 7..=9 {
        beats(s, 1).unwrap();
        write_frame(s, &written_of(frame, frame - 6, 3)).unwrap();
    }
}
fn beats(s: &mut Stream, n: u32) -> std::io::Result<()> {
    for _ in 0..n {
        write_frame(s, &Message::Heartbeat)?;
    }
    Ok(())
}
fn done(s: &mut Stream) {
    write_frame(
        s,
        &Message::Done(json!({"device":"fake"}), json!({"enabled":true})),
    )
    .unwrap()
}

/// The renderer side of each scenario, after the author sent its render.
fn stall_peer(role: &str) {
    let mut s = inherited().unwrap();
    assert!(matches!(next(&mut s), Request::Execute(..)));
    match role {
        "sparse" | "all_hits" => {
            let cached = if role == "sparse" { 6 } else { 9 };
            write_frame(
                &mut s,
                &Message::Progress(
                    ProgressEvent::new(
                        "job",
                        15,
                        cached,
                        9,
                        ba_commands::handlers::render::CACHE_HIT_STAGE,
                    ),
                    None,
                ),
            )
            .unwrap();
            let plan = if role == "sparse" {
                vec![7, 12, 14]
            } else {
                vec![]
            };
            write_frame(&mut s, &Message::FramePlan(plan)).unwrap();
            if role == "sparse" {
                // The first actual frame can still take arbitrarily long.
                beats(&mut s, GIVE_UP).unwrap();
                write_frame(&mut s, &written(7, 7)).unwrap();
            }
            if beats(&mut s, GIVE_UP * 11).is_ok() {
                done(&mut s);
            }
            let _: Result<Option<Request>, _> = read_frame(&mut s);
        }
        "stuck" => {
            eprintln!("stuck renderer: waiting for a pipeline nobody builds");
            // One frame after a beat, then only heartbeats: alive, never progressing.
            beats(&mut s, 1).unwrap();
            write_frame(&mut s, &written(7, 1)).unwrap();
            if beats(&mut s, GIVE_UP).is_ok() {
                done(&mut s);
            }
            // Killed: the author stops reading. Wait for the end without writing.
            let _: Result<Option<Request>, _> = read_frame(&mut s);
        }
        "steady" => {
            // An hour queued for GPU admission counts for nothing.
            write_frame(&mut s, &admission(true)).unwrap();
            beats(&mut s, 3600).unwrap();
            write_frame(&mut s, &admission(false)).unwrap();
            // Frames slower than the floor, each within 10x the slowest before it.
            let mut frame = 7;
            for gap in [5, 3, 9, 40, 90] {
                beats(&mut s, gap).unwrap();
                frame += 1;
                write_frame(&mut s, &written(frame, frame - 7)).unwrap();
            }
            done(&mut s);
        }
        "long_first" => {
            // Kernels compile and an 8K first frame renders, with nothing to report.
            beats(&mut s, GIVE_UP).unwrap();
            write_frame(&mut s, &written(1, 1)).unwrap();
            done(&mut s);
        }
        "still" => {
            // An in-memory render.frame reports no frame at all.
            beats(&mut s, GIVE_UP).unwrap();
            done(&mut s);
        }
        "tail" => {
            // All three frames, fast (limit: the floor or 10 beats), then 4K frame stats far
            // longer in all, each step within the limit, then an MP4 encode that reports nothing
            // for far longer than the limit.
            last_frames(&mut s);
            for _ in 0..20 {
                beats(&mut s, 9).unwrap();
                write_frame(&mut s, &step("stats")).unwrap();
            }
            write_frame(&mut s, &step(ENCODE_STAGE)).unwrap();
            beats(&mut s, GIVE_UP).unwrap();
            write_frame(&mut s, &step(ENCODED_STAGE)).unwrap();
            done(&mut s);
        }
        "stats_stall" => {
            // All three frames, two frames' stats, then nothing but heartbeats.
            last_frames(&mut s);
            for _ in 0..2 {
                beats(&mut s, 1).unwrap();
                write_frame(&mut s, &step("stats")).unwrap();
            }
            if beats(&mut s, GIVE_UP).is_ok() {
                done(&mut s);
            }
            let _: Result<Option<Request>, _> = read_frame(&mut s);
        }
        "bystander" => done(&mut s),
        _ => unreachable!("{role}"),
    }
}

fn stall_lane(name: &str, role: &str, logs: Option<&Logs>) -> Lane {
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.arg(name)
        .args(["--exact", "--nocapture"])
        .env(STALL_ROLE, role)
        .stdout(Stdio::null());
    let mut lane = Lane::spawn(cmd, logs).unwrap();
    lane.clock = Clock::Beats(0, Duration::from_secs(1));
    lane
}

fn render(
    local: &mut Local,
    op: Operation,
    frames: Option<(i32, i32)>,
) -> Result<Outcome, CommandError> {
    local.execute(Task {
        #[cfg(feature = "farm")]
        farm_job: None,
        op,
        params: json!({}),
        scene: Scene::Exact {
            revision: 1,
            digest: 0,
            routing: vec![],
            document_path: None,
        },
        scratch: std::env::temp_dir(),
        config: BaConfig {
            render_stall_secs: 2,
            ..Default::default()
        },
        frames,
        extensions: Vec::new(),
        metal_tile_cap: None,
    })
}

/// Run `author` in a process of its own, as production does: other daemon unit tests set
/// process-wide STOPPING, which cancels every render. Each renderer is a process too.
fn stall_test(name: &str, author: impl FnOnce()) {
    match std::env::var(STALL_ROLE).as_deref() {
        Ok("author") => author(),
        Ok(role) => stall_peer(role),
        Err(_) => {
            let status = Command::new(std::env::current_exe().unwrap())
                .arg(name)
                .args(["--exact", "--nocapture"])
                .env(STALL_ROLE, "author")
                .status()
                .unwrap();
            assert!(status.success(), "stall test author: {status}");
        }
    }
}

#[test]
fn a_heartbeating_renderer_that_writes_no_frame_is_stopped_as_stalled() {
    const NAME: &str =
        "renderer::tests::a_heartbeating_renderer_that_writes_no_frame_is_stopped_as_stalled";
    stall_test(NAME, || {
        let dir = std::env::temp_dir().join(format!("ba-stall-logs-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let logs = Logs {
            dir: dir.clone(),
            session: "shot".into(),
        };
        let mut local = Local::new(&Default::default());
        let stuck = stall_lane(NAME, "stuck", Some(&logs));
        let pid = stuck.child.id();
        let log = dir.join(format!("shot.renderer-{pid}.log"));
        assert_eq!(stuck.log, Some(worker_log::Destination::File(log.clone())));
        local.lane = Some(stuck);
        // Another session's renderer, alive through all of this.
        let mut other = Local::new(&Default::default());
        other.lane = Some(stall_lane(NAME, "bystander", None));

        let err = match render(&mut local, Operation::Sequence, Some((6, 1))) {
            Ok(_) => panic!("a renderer that stopped writing frames rendered"),
            Err(err) => err,
        };
        assert_eq!(err.code, ErrorCode::Timeout, "{err:?}");
        // Frame 7 was written; the next one of the range stalled.
        assert!(
            err.message.starts_with("GPU render stalled on frame 8:"),
            "{}",
            err.message
        );
        assert!(
            err.message.contains("last frame written: 7 (1 of 9)"),
            "{}",
            err.message
        );
        assert!(
            err.message.contains(&log.display().to_string()),
            "{}",
            err.message
        );
        let details = err.details.unwrap();
        assert_eq!(details["frame"], 8);
        assert_eq!(details["worker_pid"], pid);
        assert_eq!(details["worker_log"], json!(log));
        // The lane is gone and its process ended by pid; the other renderer still works.
        assert!(local.lane.is_none());
        assert!(gpu::state(true, false)["worker_pid"].is_null());
        assert!(matches!(
            render(&mut other, Operation::Sequence, Some((6, 1))),
            Ok(Outcome::Rendered(_))
        ));
        // The same executor serves the next render on a fresh renderer.
        local.lane = Some(stall_lane(NAME, "bystander", None));
        assert!(matches!(
            render(&mut local, Operation::Sequence, Some((6, 1))),
            Ok(Outcome::Rendered(_))
        ));
        // The stuck renderer's stderr is in its log. Its copier finishes once the pipe closes;
        // the wait only guards against a hung gate, nothing measures it.
        let deadline = Instant::now() + Duration::from_secs(60);
        while !std::fs::read_to_string(&log)
            .unwrap_or_default()
            .contains("waiting for a pipeline nobody builds")
        {
            assert!(
                Instant::now() < deadline,
                "no renderer stderr in {}",
                log.display()
            );
            std::thread::yield_now();
        }
        std::fs::remove_dir_all(&dir).unwrap();
    });
}

#[test]
fn slow_steady_frames_and_admission_waits_are_never_a_stall() {
    const NAME: &str = "renderer::tests::slow_steady_frames_and_admission_waits_are_never_a_stall";
    stall_test(NAME, || {
        let mut local = Local::new(&Default::default());
        local.lane = Some(stall_lane(NAME, "steady", None));
        assert!(matches!(
            render(&mut local, Operation::Sequence, Some((7, 1))),
            Ok(Outcome::Rendered(_))
        ));
        assert!(local.lane.is_some());
    });
}

#[test]
fn a_long_first_frame_is_never_timed() {
    const NAME: &str = "renderer::tests::a_long_first_frame_is_never_timed";
    stall_test(NAME, || {
        let mut local = Local::new(&Default::default());
        local.lane = Some(stall_lane(NAME, "long_first", None));
        assert!(matches!(
            render(&mut local, Operation::Sequence, Some((1, 1))),
            Ok(Outcome::Rendered(_))
        ));
        assert!(local.lane.is_some());
    });
}

#[test]
fn a_single_frame_without_progress_is_never_timed() {
    const NAME: &str = "renderer::tests::a_single_frame_without_progress_is_never_timed";
    stall_test(NAME, || {
        let mut local = Local::new(&Default::default());
        local.lane = Some(stall_lane(NAME, "still", None));
        assert!(matches!(
            render(&mut local, Operation::Frame, Some((1, 1))),
            Ok(Outcome::Rendered(_))
        ));
        assert!(local.lane.is_some());
    });
}

#[test]
fn watchdog_tracks_sparse_repairs_and_fully_cached_jobs() {
    const NAME: &str = "renderer::tests::watchdog_tracks_sparse_repairs_and_fully_cached_jobs";
    stall_test(NAME, || {
        for role in ["sparse", "all_hits"] {
            let mut local = Local::new(&Default::default());
            local.lane = Some(stall_lane(NAME, role, None));
            let Err(error) = render(&mut local, Operation::Sequence, Some((7, 1))) else {
                panic!("missed {role} stall")
            };
            assert_eq!(error.code, ErrorCode::Timeout);
            let details = error.details.unwrap();
            if role == "sparse" {
                assert!(
                    error.message.starts_with("GPU render stalled on frame 12:"),
                    "{}",
                    error.message
                );
                assert_eq!(details["frame"], 12);
                assert_eq!(details["last_frame"], 7);
                assert_eq!(details["frames_done"], 7);
            } else {
                assert!(
                    error
                        .message
                        .starts_with("GPU render stalled after its last frame:"),
                    "{}",
                    error.message
                );
                assert_eq!(details["frame"], Value::Null);
                assert_eq!(details["frames_done"], 9);
            }
            assert!(local.lane.is_none());
        }
    });
}

#[test]
fn a_stall_in_the_frame_stats_is_stopped() {
    const NAME: &str = "renderer::tests::a_stall_in_the_frame_stats_is_stopped";
    stall_test(NAME, || {
        let mut local = Local::new(&Default::default());
        local.lane = Some(stall_lane(NAME, "stats_stall", None));
        let err = match render(&mut local, Operation::Sequence, Some((7, 1))) {
            Ok(_) => panic!("a renderer stuck in its frame stats rendered"),
            Err(err) => err,
        };
        assert_eq!(err.code, ErrorCode::Timeout, "{err:?}");
        assert!(
            err.message
                .starts_with("GPU render stalled after its last frame:"),
            "{}",
            err.message
        );
        assert!(local.lane.is_none());
    });
}

#[test]
fn work_after_the_last_frame_is_progress() {
    const NAME: &str = "renderer::tests::work_after_the_last_frame_is_progress";
    stall_test(NAME, || {
        let mut local = Local::new(&Default::default());
        local.lane = Some(stall_lane(NAME, "tail", None));
        assert!(matches!(
            render(&mut local, Operation::Sequence, Some((7, 1))),
            Ok(Outcome::Rendered(_))
        ));
        assert!(local.lane.is_some());
    });
}

#[test]
fn changed_camera_refuses_a_byte_identical_stage() {
    let mut expected = vec![None; ROUTING.len()];
    let index = ROUTING
        .iter()
        .position(|p| *p == "scene.camera.name")
        .unwrap();
    expected[index] = Some("Hero".into());
    let mut actual = expected.clone();
    actual[index] = Some("Cutaway".into());
    let err = verify_routing(&expected, &actual).unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidState);
    assert_eq!(
        err.details.unwrap()["first_difference"]["section"],
        "scene.camera.name"
    );
}

#[cfg(feature = "farm")]
#[test]
fn cancelled_publisher_rolls_back_before_returning_to_author() {
    use ba_commands::handlers::render::PUBLISH_STAGE;
    use std::fs;
    const NAME: &str = "renderer::tests::cancelled_publisher_rolls_back_before_returning_to_author";
    let root = ba_protocol::platform::runtime_dir();
    match std::env::var(STALL_ROLE).as_deref() {
        Ok("publisher") => {
            let mut socket = inherited().unwrap();
            assert!(matches!(next(&mut socket), Request::Execute(..)));
            let files = ["one", "two"].map(|name| (root.join("src"), root.join(name)));
            ba_supervisor::farm::publication::publish(&root, &files, || {
                if fs::read(root.join("one")).unwrap() == b"new" {
                    write_frame(&mut &socket, &step(PUBLISH_STAGE)).unwrap();
                    // The author must kill this process between renames.
                    let _: Result<Option<Request>, _> = read_frame(&mut &socket);
                }
                false
            })
            .unwrap();
        }
        Ok("author") => {
            fs::write(root.join("src"), b"new").unwrap();
            for name in ["one", "two"] {
                fs::write(root.join(name), b"old").unwrap();
            }
            let cancel = Arc::new(AtomicBool::new(false));
            let scope = Arc::new(jobs::JobScope::new("test", cancel.clone(), move |e| {
                if e.stage == PUBLISH_STAGE {
                    cancel.store(true, std::sync::atomic::Ordering::SeqCst);
                }
            }));
            let mut local = Local::new(&Default::default());
            local.lane = Some(stall_lane(NAME, "publisher", None));
            let result = jobs::with_job_scope(scope, || {
                local.execute(Task {
                    farm_job: None,
                    op: Operation::Sequence,
                    params: json!({}),
                    scene: Scene::Exact {
                        revision: 1,
                        digest: 0,
                        routing: vec![],
                        document_path: None,
                    },
                    scratch: root.clone(),
                    config: BaConfig {
                        farm: true,
                        ..Default::default()
                    },
                    frames: Some((1, 1)),
                    extensions: Vec::new(),
                    metal_tile_cap: None,
                })
            });
            assert!(matches!(result,Err(e) if e.code==ErrorCode::JobCancelled));
            for name in ["one", "two"] {
                assert_eq!(fs::read(root.join(name)).unwrap(), b"old");
            }
            assert!(!root.join("farm/finish.journal").exists());
        }
        _ => {
            let dir = tempfile::tempdir().unwrap();
            let status = Command::new(std::env::current_exe().unwrap())
                .args([NAME, "--exact", "--nocapture"])
                .env(STALL_ROLE, "author")
                .env("BAKU_RUNTIME_DIR", dir.path())
                .status()
                .unwrap();
            assert!(status.success());
        }
    }
}
#[test]
fn metal_watchdog_failure_retires_wedged_renderer_immediately() {
    const ROLE: &str = "RENDER_WATCHDOG_RETIRE_ROLE";
    const NAME: &str =
        "renderer::tests::metal_watchdog_failure_retires_wedged_renderer_immediately";
    match std::env::var(ROLE).as_deref() {
        Ok("peer") => {
            let mut s = inherited().unwrap();
            // 1. Generic BlenderError: lane stays alive for the next request.
            let _ = next(&mut s);
            write_frame(
                &mut s,
                &Message::Failed(
                    CommandError::new(ErrorCode::BlenderError, "generic shader warning").to_body(),
                ),
            )
            .unwrap();
            // 2. macOS Metal ImpactingInteractivity watchdog error: parent must retire & kill us.
            let _ = next(&mut s);
            write_frame(
                &mut s,
                &Message::Failed(
                    CommandError::new(
                        ErrorCode::BlenderError,
                        "Command buffer not completed. status = 5. Error Domain=MTLCommandBufferErrorDomain Code=1 \"Impacting Interactivity (0000000e:kIOGPUCommandBufferCallbackErrorImpactingInteractivity)\"",
                    )
                    .to_body(),
                ),
            )
            .unwrap();
            // Block until terminated by parent.
            let _ = read_frame::<_, Request>(&mut s);
        }
        Ok("author") => {
            let mut cmd = Command::new(std::env::current_exe().unwrap());
            cmd.env(ROLE, "peer")
                .args([NAME, "--exact", "--nocapture"])
                .stdout(Stdio::null());
            let lane = Lane::spawn(cmd, None).unwrap();
            let mut local = Local::new(&Default::default());
            local.lane = Some(lane);

            let err1 = local.send(Request::Reserve, None).err().unwrap();
            assert_eq!(err1.code, ErrorCode::BlenderError);
            assert!(
                local.lane.is_some(),
                "non-watchdog error must keep warm lane alive"
            );

            let err2 = local.send(Request::Reserve, None).err().unwrap();
            assert_eq!(err2.code, ErrorCode::BlenderError);
            assert!(
                render::metal_watchdog::is_metal_watchdog_error(&err2),
                "expected Metal watchdog error: {err2:?}"
            );
            assert!(
                local.lane.is_none(),
                "Metal watchdog error must immediately retire wedged renderer lane"
            );
        }
        _ => {
            let status = Command::new(std::env::current_exe().unwrap())
                .args([NAME, "--exact", "--nocapture"])
                .env(ROLE, "author")
                .status()
                .unwrap();
            assert!(
                status.success(),
                "metal watchdog retire test failed: {status}"
            );
        }
    }
}

#[test]
fn gpu_info_json_and_probe_info_match_session_schema() {
    let cpu = NativeEngine::init_default(false).unwrap();
    let cpu_info: Value = serde_json::from_str(&cpu.gpu_info_json().unwrap()).unwrap();
    assert_eq!(cpu_info["enabled"], false);
    assert_eq!(cpu_info["backend"], "NONE");

    let gpu_eng = NativeEngine::init_default(true).unwrap();
    let gpu_info: Value = serde_json::from_str(&gpu_eng.gpu_info_json().unwrap()).unwrap();
    assert_eq!(gpu_info["enabled"], true);
    assert_eq!(gpu_info["backend"], "lazy");

    let probe = WorkerProbe {
        device: "METAL".into(),
        version: "ba-cycles-worker BSG1 Cycles 5.3.0".into(),
        renderer: Some("Apple M5 Max (GPU - 40 cores)".into()),
        vendor: Some("Apple".into()),
    };
    let merged = build_gpu_info(&gpu_eng, &probe).unwrap();
    assert_eq!(merged["enabled"], true);
    assert_eq!(merged["backend"], "METAL");
    assert_eq!(merged["renderer"], "Apple M5 Max (GPU - 40 cores)");
    assert_eq!(merged["vendor"], "Apple");
    assert_eq!(merged["version"], "ba-cycles-worker BSG1 Cycles 5.3.0");

    // Verify all required gpu fields in session.info / session.ping specs are covered.
    let specs = SpecRegistry::load_all();
    let mut state = merged.clone();
    state["cycles_device"] = json!("METAL");
    for cmd in ["session.ping", "session.info"] {
        let schema = &specs.get(cmd).unwrap().result_schema["properties"]["gpu"];
        for req in schema["required"].as_array().unwrap() {
            let key = req.as_str().unwrap();
            assert!(
                !state[key].is_null(),
                "{cmd} gpu required field '{key}' missing from {state}"
            );
        }
        assert!(state["backend"].is_string());
    }
}

#[cfg(unix)]
fn platform_gpu() -> &'static str {
    if cfg!(target_os = "macos") {
        "METAL"
    } else {
        "OPTIX"
    }
}

#[test]
fn probe_candidates_match_supported_gpu_backends() {
    let expected = if cfg!(target_os = "macos") {
        vec!["METAL"]
    } else {
        vec!["OPTIX", "CUDA"]
    };
    for req in ["AUTO", "CPU", "", "auto", "cpu"] {
        assert_eq!(probe_candidates(req), expected, "{req}");
    }
    assert!(probe_candidates("HIP").is_empty());
    assert!(probe_candidates("ONEAPI").is_empty());
    if cfg!(target_os = "macos") {
        assert!(probe_candidates("OPTIX").is_empty());
        assert!(probe_candidates("CUDA").is_empty());
    } else {
        assert!(probe_candidates("METAL").is_empty());
    }
}

#[cfg(unix)]
#[test]
fn probe_worker_rejects_missing_or_unusable_gpu_and_parses_device() {
    use std::os::unix::fs::PermissionsExt;
    let dir = std::env::temp_dir().join(format!("ba-probe-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // Missing executable -> InvalidState.
    let err = probe_worker_for_device(&dir.join("missing"), "AUTO").unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidState, "{err:?}");

    let write_script = |name: &str, body: &str| {
        let path = dir.join(name);
        std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path
    };

    // Missing 'serve' feature -> InvalidState.
    let no_serve = write_script(
        "no-serve",
        "echo 'ba-cycles-worker 5.3.0'\necho 'features=aovs,bake'",
    );
    let err = probe_worker_for_device(&no_serve, "AUTO").unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidState, "{err:?}");

    // Unsupported backends (HIP, ONEAPI) are refused without spawning the worker.
    let marker = dir.join("invoked");
    let spy = write_script("spy", &format!("touch '{}'\nexit 1", marker.display()));
    for unsupported in ["HIP", "ONEAPI"] {
        let err = probe_worker_for_device(&spy, unsupported).unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidState, "{unsupported}: {err:?}");
        assert!(!marker.exists(), "{unsupported} must not spawn worker");
    }

    // No usable GPU device -> InvalidState for both AUTO and CPU (never starts
    // the GPU replica on a host without a GPU).
    let no_gpu = write_script(
        "no-gpu",
        r#"if [ "$1" = "--version" ]; then
  echo 'ba-cycles-worker 5.3.0'
  echo 'features=serve'
  exit 0
fi
if [ "$4" = "CPU" ]; then
  echo 'device=Fake CPU id=CPU' >&2
  exit 0
fi
echo "ba-cycles-worker: requested device unavailable: $4" >&2
exit 1"#,
    );
    for req in ["AUTO", "CPU"] {
        let err = probe_worker_for_device(&no_gpu, req).unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidState, "{req}: {err:?}");
    }

    // Usable GPU device -> parsed renderer, vendor, version; CPU startup still
    // reports the real GPU backend rather than backend="CPU".
    let gpu = write_script(
        "ok-gpu",
        r#"if [ "$1" = "--version" ]; then
  echo 'ba-cycles-worker BSG1 Cycles 5.3.0'
  echo 'features=aovs,serve'
  exit 0
fi
if [ "$4" = "METAL" ]; then
  echo 'device=Apple M5 Max (GPU - 40 cores) id=METAL_0' >&2
else
  echo "device=NVIDIA RTX 5090 id=${4}_0" >&2
fi"#,
    );
    let backend = platform_gpu();
    let found = probe_worker_for_device(&gpu, backend).unwrap();
    assert_eq!(found.device, backend);
    assert_eq!(found.version, "ba-cycles-worker BSG1 Cycles 5.3.0");
    if cfg!(target_os = "macos") {
        assert_eq!(found.vendor.as_deref(), Some("Apple"));
        assert_eq!(
            found.renderer.as_deref(),
            Some("Apple M5 Max (GPU - 40 cores)")
        );
    } else {
        assert_eq!(found.vendor.as_deref(), Some("NVIDIA"));
        assert_eq!(found.renderer.as_deref(), Some("NVIDIA RTX 5090"));
    }

    let cpu_probe = probe_worker_for_device(&gpu, "CPU").unwrap();
    assert_eq!(cpu_probe.device, backend);
    let engine = NativeEngine::init_default(true).unwrap();
    let info = build_gpu_info(&engine, &cpu_probe).unwrap();
    assert_eq!(info["enabled"], true);
    assert_eq!(info["backend"], backend);
    assert_ne!(info["backend"], "CPU");

    // Replica::set_device probes the worker for non-CPU devices, refuses with
    // InvalidState leaving config untouched on failure, and skips probing for CPU.
    let make_replica = |session: &str, worker: std::path::PathBuf, initial: &str| Replica {
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        external: None,
        worker,
        engine: NativeEngine::init_default(true).unwrap(),
        commands: HandlerRegistry::new(),
        specs: SpecRegistry::load_all(),
        state: SessionState::new(session),
        config: BaConfig {
            cycles_device: initial.to_owned(),
            ..Default::default()
        },
        revision: None,
        changed: None,
        render_data: None,
        pressure_read: Instant::now(),
        identity: json!({}),
    };

    let mut failing = make_replica("set-device-failing", no_gpu.clone(), "CPU");
    let err = failing.set_device(backend).unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidState, "{err:?}");
    assert_eq!(failing.config.cycles_device, "CPU");
    let err = failing.set_device("HIP").unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidState, "{err:?}");
    assert_eq!(failing.config.cycles_device, "CPU");
    drop(failing);

    let mut spy_replica = make_replica("set-device-cpu", spy, backend);
    spy_replica.set_device("CPU").unwrap();
    assert_eq!(spy_replica.config.cycles_device, "CPU");
    assert!(!marker.exists(), "set_device(CPU) must not spawn worker");
    drop(spy_replica);

    let mut working = make_replica("set-device-working", gpu, "CPU");
    working.set_device(backend).unwrap();
    assert_eq!(working.config.cycles_device, backend);
    drop(working);

    let _ = std::fs::remove_dir_all(&dir);
}
