//! Receipt phases (`ba_commands::phases`): queue_wait_ms, eval_ms and exec_ms of
//! spatial.clearance and render.* against an independent timeline model, through hostile worker
//! receipts, and on a real engine behind a session queue and a held GPU slot.
use ba_commands::handlers::jobs;
use ba_commands::phases::Clock;
use ba_commands::{HandlerRegistry, NativeEngine, SessionState};
use ba_core::engine_abi::{BaConfig, ErrorCode, GpuMode};
use ba_commands::spec_abi::SpecRegistry;
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use tear_pbt::prelude::*;

const KEYS: [&str; 3] = ["queue_wait_ms", "eval_ms", "exec_ms"];

struct HeldSlot(std::fs::File);

impl Drop for HeldSlot {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

fn hold_gpu_slot(prefix: &std::path::Path, slots: usize) -> HeldSlot {
    for index in 1..=slots.max(1) {
        let path = std::path::PathBuf::from(format!("{}-{index}.lock", prefix.display()));
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .expect("open gpu slot lock");
        if file.try_lock().is_ok() {
            return HeldSlot(file);
        }
    }
    panic!("the slot is free between commands");
}

fn us(n: i32) -> Duration {
    Duration::from_micros(n as u64)
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

/// The three phases of a result: present, finite and never negative.
fn phases(result: &Value) -> [f64; 3] {
    KEYS.map(|key| {
        let value = result[key].as_f64().unwrap_or(f64::NAN);
        assert!(value.is_finite() && value >= 0.0, "{key} in {result}");
        value
    })
}

/// Steps of a command: (kind, microseconds). 0 works, 1 waits for a slot, 2 waits for kernels,
/// 3 starts (even) or stops (odd) the execution.
fn steps() -> Gen<Vec<(i32, i32)>> {
    r#gen::vec(
        r#gen::tuple((r#gen::i32_range(0..=3), r#gen::i32_range(0..=2_000_000))),
        0..=24,
    )
}

/// Drive a clock through `steps` from `t0`; returns it with the time it reached.
fn drive(steps: &[(i32, i32)], t0: Instant) -> (Clock, Instant) {
    let mut clock = Clock::new();
    let mut now = t0;
    for &(kind, d) in steps {
        match kind {
            0 => now += us(d),
            1 | 2 => {
                now += us(d);
                clock.wait(us(d), kind == 2);
            }
            _ if d % 2 == 0 => clock.start(now),
            _ => clock.stop(now),
        }
    }
    (clock, now)
}

#[tear_pbt::test(profile = "pr")]
fn every_prefix_of_a_command_splits_like_its_timeline() {
    property(
        r#gen::tuple((r#gen::i32_range(0..=5_000_000), steps())),
        |_, (queued, steps)| {
            let t0 = Instant::now();
            // The model: time is execution while it runs and evaluation otherwise; a wait is
            // neither, whenever it happens.
            let [mut waited, mut compiled, mut eval, mut exec] = [Duration::ZERO; 4];
            let mut running = false;
            for (n, &(kind, d)) in steps.iter().enumerate() {
                match kind {
                    0 if running => exec += us(d),
                    0 => eval += us(d),
                    1 => waited += us(d),
                    2 => compiled += us(d),
                    _ => running = d % 2 == 0,
                }
                // A command can end, fail or be cancelled after any step.
                let (clock, now) = drive(&steps[..=n], t0);
                let total = now - t0;
                let split = clock.split(us(queued), total, now);
                assert_eq!(split, [us(queued) + waited, eval, exec]);
                assert_eq!(
                    split.iter().sum::<Duration>() + compiled,
                    us(queued) + total,
                    "every microsecond is in exactly one place"
                );
            }
        },
    )
    .property_id("P-PHASES-1")
    .seed(0xba_9a_01)
    .check();
}

#[tear_pbt::test(profile = "pr")]
fn receipts_stay_finite_and_inside_the_call_whatever_a_worker_reported() {
    let number = || r#gen::option(r#gen::f64());
    property(
        r#gen::tuple((
            r#gen::i32_range(0..=5_000_000),
            r#gen::i32_range(0..=5_000_000),
            steps(),
            r#gen::option(r#gen::tuple((number(), number(), number()))),
            r#gen::bool(),
        )),
        |_, (queued, total, steps, worker, consistent)| {
            let (queued, total) = (us(queued), us(total));
            let t0 = Instant::now();
            let now = t0 + total;
            // Its own clock may even have run past the end: a worker's replaces it, or it is cut.
            let (mut clock, _) = drive(&steps, t0);
            let mut result = json!({"path": "frame.png"});
            // A worker that measured inside this call, or (not consistent) anything at all.
            let mut expected = None;
            if let Some((wait, exec, kernels)) = worker {
                if consistent {
                    clock = Clock::new();
                    let part = |x: Option<f64>, of: f64| {
                        let x = x.filter(|x| x.is_finite()).unwrap_or(0.5);
                        (x.abs().fract() * of * 1000.0).round() / 1000.0
                    };
                    let wait = part(wait, ms(total));
                    let exec = part(exec, ms(total) - wait);
                    let kernels = part(kernels, (ms(total) - wait - exec).max(0.0));
                    result["queue_wait_ms"] = json!(wait);
                    result["exec_ms"] = json!(exec);
                    result["kernel_compile_ms"] = json!(kernels);
                    if wait + exec + kernels <= ms(total) {
                        expected =
                            Some([ms(queued) + wait, ms(total) - wait - exec - kernels, exec]);
                    }
                } else {
                    for (key, value) in [
                        ("queue_wait_ms", wait),
                        ("exec_ms", exec),
                        ("kernel_compile_ms", kernels),
                    ] {
                        if let Some(value) = value {
                            result[key] = json!(value);
                        }
                    }
                }
            }
            clock.report(&mut result, queued, total, now);
            let [queue, eval, exec] = phases(&result);
            // Rounded to the microsecond: three fields are at most 1.5 us over.
            assert!(
                queue + eval + exec <= ms(queued + total) + 0.0015,
                "{result}"
            );
            assert!(eval + exec <= ms(total) + 0.001, "{result}");
            assert!(queue >= ms(queued) - 0.0005, "{result}");
            assert_eq!(result["path"], "frame.png");
            if let Some(expected) = expected {
                for (got, want) in [queue, eval, exec].into_iter().zip(expected) {
                    assert!((got - want).abs() <= 0.002, "{got} vs {want} in {result}");
                }
            }
            // Only an object is a receipt.
            for mut other in [json!(null), json!([1]), json!("x")] {
                let before = other.clone();
                clock.report(&mut other, queued, total, now);
                assert_eq!(other, before);
            }
        },
    )
    .property_id("P-PHASES-2")
    .seed(0xba_9a_02)
    .check();
}

const SCENE: &str = r#"
for (const [name, x] of [["A", 0], ["B", 3]]) {
    bpy.ops.mesh.primitive_cube_add({location: [x, 0, 0]});
    C.active_object.name = name;
}
const cam = D.objects.new("Cam", D.cameras.new("Cam"));
C.scene.collection.objects.link(cam);
cam.location = [4, -4, 3];
cam.rotation_euler = [1.1, 0, 0.785];
C.scene.camera = cam;
C.scene.render.engine = "CYCLES";
"#;

#[tear_pbt::test(profile = "pr")]
fn real_commands_report_the_session_queue_and_the_slot_they_waited_for() {
    property(
        r#gen::tuple((
            r#gen::i32_range(0..=40),
            r#gen::i32_range(0..=80),
            r#gen::i32_range(0..=5),
            r#gen::bool(),
        )),
        |_, (queue, hold, kind, cancel_first)| {
            let mut engine = NativeEngine::new().unwrap();
            {
                let dir = tempfile::tempdir().unwrap();
                let prefix = dir.path().join("slot");
                let handlers = HandlerRegistry::new();
                let specs = SpecRegistry::load_all();
                let mut state = SessionState::new("tear-phases");
                // CPU renders queue for the one slot, so admission is real without a GPU.
                let mut config = BaConfig {
                    gpu: GpuMode::Off,
                    cycles_device: "CPU".into(),
                    gpu_slots: 1,
                    gpu_slots_for_cpu_renders: true,
                    gpu_slot_prefix: Some(prefix.clone()),
                    ..Default::default()
                };
                // Admit, queue for `queue` ms as behind a session's other work, then run.
                let mut call =
                    |cmd: &str, params: Value, queue: u64, admitted: &mut dyn FnMut()| {
                        let request = handlers.admit(cmd, &params, &specs)?.queued();
                        admitted();
                        std::thread::sleep(Duration::from_millis(queue));
                        handlers.run(&request, &mut engine, &mut state, &mut config, &specs)
                    };
                let reset = json!({"width": 16, "height": 16, "samples": 1});
                call("session.reset", reset, 0, &mut || {}).unwrap();
                call("script.run", json!({"code": SCENE}), 0, &mut || {}).unwrap();
                let frame = |name: &str| json!({"path": dir.path().join(name), "attach": "none"});
                let hold_slot = || hold_gpu_slot(&prefix, 1);

                if cancel_first {
                    // A render cancelled while it queues leaves nothing behind for the next.
                    let slot = hold_slot();
                    let gone = Arc::new(AtomicBool::new(false));
                    let flag = Arc::clone(&gone);
                    let cancel = std::thread::spawn(move || {
                        std::thread::sleep(Duration::from_millis(15));
                        flag.store(true, Ordering::SeqCst);
                    });
                    let error = jobs::with_request_cancel(gone, || {
                        call("render.frame", frame("cancelled.png"), 0, &mut || {})
                    })
                    .unwrap_err();
                    assert_eq!(error.code, ErrorCode::JobCancelled, "{error:?}");
                    cancel.join().unwrap();
                    drop(slot);
                }

                let (cmd, params) = match kind {
                    0 => ("spatial.clearance", json!({"a": "A", "b": "B"})),
                    1 => (
                        "spatial.clearance",
                        json!({"pairs": [["A", "B"]], "frame_start": 1, "frame_end": 3}),
                    ),
                    2 => ("render.frame", frame("frame.png")),
                    3 => ("render.sequence",json!({"out_dir":dir.path().join("seq"),"frame_start":1,"frame_end":2})),
                    4 => ("render.contact_sheet",json!({"path":dir.path().join("sheet.png"),"frames":[1,2],"tile_width":32,"tile_height":32})),
                    _ => ("script.run",json!({"code":"return await ba.render.frame(params);","params":frame("nested.png")})),
                };
                // Another session's render holds the slot for `hold` ms from the admission on.
                let mut slot = Some(hold_slot());
                let mut release = None;
                let sent = Instant::now();
                let result = call(cmd, params, queue as u64, &mut || {
                    let slot = slot.take();
                    release = Some(std::thread::spawn(move || {
                        std::thread::sleep(Duration::from_millis(hold as u64));
                        drop(slot);
                    }));
                })
                .unwrap();
                let wall = ms(sent.elapsed());
                release.unwrap().join().unwrap();
                let result = if kind == 5 { &result["result"] } else { &result };
                let [queued, eval, exec] = phases(result);
                assert!(queued + eval + exec <= wall + 1.0, "{result} in {wall} ms");
                let number = |key: &str| result[key].as_f64().unwrap_or(0.0);
                let gpu = number("gpu_wait_ms");
                // The session's queue is in queue_wait_ms on top of the slot's, never instead.
                if kind == 5 {
                    assert_eq!(result["queue_wait_ms"], result["gpu_wait_ms"], "{result}");
                } else {
                    assert!(queued - gpu >= queue as f64 - 0.001, "{result}");
                }
                if kind >= 2 {
                    // Not admitted before the slot is free: waiting and the work before it
                    // cover the hold, and elapsed_ms is the four parts, none counted twice.
                    if kind != 5 {
                        assert!(queued + eval >= hold as f64 - 0.001, "{result}");
                    }
                    assert!(exec > 0.0, "{result}");
                    let parts = gpu + number("kernel_compile_ms") + eval + exec;
                    let omitted = matches!(kind,3|4) && result.get("gpu_wait_ms").is_none();
                    let residual = number("elapsed_ms") - parts;
                    assert!((-0.02..=if omitted {1.02} else {0.02}).contains(&residual), "{result}");
                } else {
                    assert!(result.get("gpu_wait_ms").is_none(), "{result}");
                }

                // Inside a script the call queued for nothing, however long the script waited.
                let nested = call(
                    "script.run",
                    json!({"code": "return await ba.spatial.clearance({a: 'A', b: 'B'});"}),
                    queue as u64,
                    &mut || {},
                )
                .unwrap();
                assert_eq!(nested["result"]["queue_wait_ms"], 0.0, "{nested}");
                phases(&nested["result"]);
            }
        },
    )
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-PHASES-3")
    .seed(0xba_9a_03)
    .check();
}
