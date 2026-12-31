//! Measurement runners for the toy scene, an optional external scene,
//! init probes, and optional Cycles checks.
//!
//! Every timing is a median of `repeat` runs unless the metric name says
//! otherwise. Previews are rendered twice and the warm (second) call is reported;
//! the first call's cost is attached as a note. Renders use the same preview
//! presets the agent-facing commands use: Workbench, EEVEE with `simplify_subdiv
//! = 0`, and full-fidelity EEVEE.

use crate::report::{Comparison, Metric, Report, round3};
use crate::scene;
use ba_commands::spec_abi::SpecRegistry;
use ba_commands::{HandlerRegistry, NativeEngine, SessionState};
use ba_core::dom::{Kind, ShimError};
use ba_core::engine_abi::{BaConfig, CommandError, PROTOCOL_VERSION, scratch_dir};
use ba_imaging::compute_image_stats;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

pub const EEVEE: &str = "BLENDER_EEVEE";
pub const WORKBENCH: &str = "BLENDER_WORKBENCH";
pub const CYCLES: &str = "CYCLES";

const PREVIEW_W: i32 = 320;
const PREVIEW_H: i32 = 180;
const PREVIEW_SAMPLES: i32 = 4;
const TOY_ANIM_FRAMES: i32 = 16;
const SCENE_ANIM_FRAMES: i32 = 16;

/// Control empty and property the external-scene section creates for its measurements.
const BENCH_CONTROL: &str = "BA_BenchControl";
const BENCH_PROP: &str = "amount";

static BENCH_SESSION_SEQ: AtomicUsize = AtomicUsize::new(0);

const MAX_FRAME_BYTES: usize = 32 * 1024 * 1024;

#[derive(Serialize, Deserialize)]
struct Request {
    #[serde(default)]
    id: Option<String>,
    cmd: String,
    #[serde(default)]
    params: Value,
    #[serde(default)]
    token: Option<String>,
    #[serde(default)]
    protocol: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    extensions: Option<String>,
}

#[derive(Serialize, Deserialize)]
struct Response {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    id: Option<String>,
    ok: bool,
    ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    result: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    error: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    build: Option<String>,
}

impl Response {
    fn ok(id: Option<String>, result: Value, ms: f64) -> Self {
        let ms = if ms.is_finite() {
            (ms * 1000.0).round() / 1000.0
        } else {
            0.0
        };
        Self {
            id,
            ok: true,
            ms,
            result: Some(result),
            error: None,
            build: None,
        }
    }
}

fn invalid_data(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

fn write_frame<W: Write, T: Serialize>(w: &mut W, msg: &T) -> io::Result<()> {
    let payload = serde_json::to_vec(msg)
        .map_err(|e| invalid_data(format!("could not serialize frame: {e}")))?;
    if payload.is_empty() {
        return Err(invalid_data("refusing to write an empty frame"));
    }
    if payload.len() > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "frame is {} bytes, exceeding the {MAX_FRAME_BYTES} byte limit",
                payload.len()
            ),
        ));
    }
    w.write_all(&(payload.len() as u32).to_be_bytes())?;
    w.write_all(&payload)?;
    w.flush()
}

fn read_frame<R: Read, T: serde::de::DeserializeOwned>(r: &mut R) -> io::Result<Option<T>> {
    let mut len_buf = [0u8; 4];
    let mut got = 0usize;
    while got < 4 {
        match r.read(&mut len_buf[got..]) {
            Ok(0) if got == 0 => return Ok(None),
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!("truncated frame length prefix: got {got} of 4 bytes"),
                ));
            }
            Ok(n) => got += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    let declared = u32::from_be_bytes(len_buf) as usize;
    if declared == 0 {
        return Err(invalid_data("invalid frame length 0"));
    }
    if declared > MAX_FRAME_BYTES {
        return Err(invalid_data(format!(
            "invalid frame length {declared}: exceeds the {MAX_FRAME_BYTES} byte limit"
        )));
    }
    let mut payload = vec![0u8; declared];
    if let Err(e) = r.read_exact(&mut payload) {
        if e.kind() == io::ErrorKind::UnexpectedEof {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("truncated JSON payload: expected {declared} bytes"),
            ));
        }
        return Err(e);
    }
    let msg = serde_json::from_slice(&payload)
        .map_err(|e| invalid_data(format!("invalid JSON frame: {e}")))?;
    Ok(Some(msg))
}

#[cfg(unix)]
type Stream = std::os::unix::net::UnixStream;
#[cfg(windows)]
type Stream = uds_windows::UnixStream;

fn connect(path: &Path) -> io::Result<Stream> {
    Stream::connect(path)
}

fn pair() -> io::Result<(Stream, Stream)> {
    Stream::pair()
}

struct BenchDispatch {
    state: SessionState,
    config: BaConfig,
    specs: SpecRegistry,
}

impl BenchDispatch {
    fn new() -> Self {
        let seq = BENCH_SESSION_SEQ.fetch_add(1, Ordering::Relaxed);
        Self {
            state: SessionState::new(format!("ba-bench-{seq}")),
            config: BaConfig::default(),
            specs: SpecRegistry::load_all(),
        }
    }

    fn dispatch(
        &mut self,
        eng: &mut NativeEngine,
        cmd: &str,
        params: &Value,
    ) -> Result<Value, CommandError> {
        HandlerRegistry::shared().dispatch(
            cmd,
            params,
            eng,
            &mut self.state,
            &mut self.config,
            &self.specs,
        )
    }
}

/// Init a fresh process (only used by the `--init-probe` child mode) and report
/// how long `NativeEngine::init_default` took.
pub fn probe_init(gpu: bool) -> Result<Value, String> {
    let t = Instant::now();
    let eng = NativeEngine::init_default(gpu).map_err(|e| e.to_string())?;
    let init_ms = elapsed_ms(t);
    let version = eng.version();
    let gpu_info = eng
        .gpu_info_json()
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(&s).ok())
        .unwrap_or(Value::Null);
    drop(eng);
    Ok(json!({
        "init_ms": round3(init_ms),
        "init_gpu": gpu,
        "blender_version": version,
        "gpu": gpu_info,
    }))
}

pub fn measure_toy(
    eng: &mut NativeEngine,
    out_dir: &Path,
    repeat: usize,
    gpu: bool,
    report: &mut Report,
) {
    let build = match scene::build_toy_scene(eng) {
        Ok(b) => b,
        Err(e) => {
            report.add(Metric::skipped(
                "toy",
                "build",
                format!("toy scene build failed: {e}"),
            ));
            return;
        }
    };
    report.add(Metric::ms("toy", "file_reset", round3(build.reset_ms)).at_most(30.0));
    report.add(Metric::ms(
        "toy",
        "build_24_objects",
        round3(build.build_ms),
    ));
    report.add(
        Metric::ms(
            "toy",
            "object_create_upload_transform",
            round3(build.per_object_ms),
        )
        .with_note("object_create + mesh_upload + transform, per object"),
    );
    report.add(Metric::ms(
        "toy",
        "camera_lights_setup",
        round3(build.setup_ms),
    ));
    report.add(Metric::count("toy", "objects", build.object_count as f64));
    for note in &build.notes {
        report.note(format!("toy: {note}"));
    }

    // Custom property hot path (controls agents drive through custom properties).
    let prop_runs = (repeat.max(5) * 20).max(50);
    let mut prop_us = Vec::with_capacity(prop_runs);
    for i in 0..prop_runs {
        let value = (i % 100) as f64 / 100.0;
        let t = Instant::now();
        if let Err(e) = scene::set_custom_prop(eng, "Controls_Toy", "amount", value) {
            report.add(Metric::skipped("toy", "custom_prop_set", e));
            return;
        }
        prop_us.push(t.elapsed().as_secs_f64() * 1_000_000.0);
    }
    report.add(Metric::us("toy", "custom_prop_set", round3(median(prop_us))).at_most(1.0));

    match median_ms(repeat, || eng.depsgraph_update()) {
        Ok(ms) => report.add(Metric::ms("toy", "depsgraph_update", round3(ms)).at_most(1.0)),
        Err(e) => report.add(Metric::skipped("toy", "depsgraph_update", e)),
    }

    let mut inspect_bytes = 0usize;
    match median_ms(repeat, || {
        eng.scene_inspect_json().map(|s| {
            inspect_bytes = s.len();
        })
    }) {
        Ok(ms) => {
            report.add(Metric::ms("toy", "scene_inspect", round3(ms)).at_most(0.5));
            report.add(Metric::bytes(
                "toy",
                "scene_inspect_bytes",
                inspect_bytes as f64,
            ));
        }
        Err(e) => report.add(Metric::skipped("toy", "scene_inspect", e)),
    }

    measure_snapshots(eng, out_dir, "toy", report);

    if gpu {
        let mut dispatch = BenchDispatch::new();
        if warm_up(eng, &mut dispatch, out_dir, report, "toy") {
            measure_previews(eng, &mut dispatch, out_dir, "toy", report);
            measure_animation(eng, &mut dispatch, out_dir, "toy", TOY_ANIM_FRAMES, report);
            measure_contact_sheets(eng, &mut dispatch, out_dir, "toy", report);
        }
    } else {
        report.add(Metric::skipped(
            "toy",
            "gpu_renders",
            "GPU benchmarks disabled (default); pass --gpu when the GPU is free",
        ));
    }
}

pub fn measure_scene(
    eng: &mut NativeEngine,
    scene: &Path,
    out_dir: &Path,
    repeat: usize,
    gpu: bool,
    heavy: bool,
    report: &mut Report,
) {
    let t = Instant::now();
    let first_open = eng.file_open(scene);
    let first_open_ms = elapsed_ms(t);
    let mut count = match first_open {
        Ok(count) => count,
        Err(e) => {
            report.add(Metric::skipped(
                "scene",
                "open_scene",
                format!("could not open {}: {e}", scene.display()),
            ));
            return;
        }
    };
    // A warm daemon opens production scenes from page cache; report the first
    // open separately and the median of repeat warm opens against the target.
    let mut open_samples = vec![first_open_ms];
    for _ in 1..repeat.max(2) {
        let t = Instant::now();
        match eng.file_open(scene) {
            Ok(n) => {
                count = n;
                open_samples.push(elapsed_ms(t));
            }
            Err(e) => {
                report.note(format!("warm reopen failed: {e}"));
                break;
            }
        }
    }
    report.add(
        Metric::ms("scene", "open_scene", round3(median(open_samples.clone())))
            .at_most(25.0)
            .with_note(format!(
                "warm median of {} opens; first open {:.1} ms (page-cache dependent)",
                open_samples.len(),
                first_open_ms
            )),
    );
    report.add(Metric::ms(
        "scene",
        "open_scene_first",
        round3(first_open_ms),
    ));
    report.add(Metric::count("scene", "objects", count as f64));

    // The scene gets its own control empty, so any .blend works.
    let ensure_control = if eng.find(Kind::Object, BENCH_CONTROL).is_ok() {
        Ok(())
    } else {
        scene::add_object(eng, "EMPTY", BENCH_CONTROL)
    };
    let mut prop_error = ensure_control
        .and_then(|_| scene::set_custom_prop(eng, BENCH_CONTROL, BENCH_PROP, 0.0))
        .err();
    let mut prop_us = Vec::with_capacity(200);
    for i in 0..200 {
        if prop_error.is_some() {
            break;
        }
        let value = (i % 100) as f64 / 100.0;
        let t = Instant::now();
        match scene::set_custom_prop(eng, BENCH_CONTROL, BENCH_PROP, value) {
            Ok(()) => prop_us.push(t.elapsed().as_secs_f64() * 1_000_000.0),
            Err(e) => {
                prop_error = Some(e);
                break;
            }
        }
    }
    match prop_error {
        None if !prop_us.is_empty() => {
            report.add(Metric::us("scene", "custom_prop_set", round3(median(prop_us))).at_most(1.0))
        }
        _ => report.add(Metric::skipped(
            "scene",
            "custom_prop_set",
            prop_error.unwrap_or_else(|| "no samples".into()),
        )),
    }

    match median_ms(repeat, || eng.depsgraph_update()) {
        Ok(ms) => report.add(Metric::ms("scene", "depsgraph_update", round3(ms)).at_most(1.0)),
        Err(e) => report.add(Metric::skipped("scene", "depsgraph_update", e)),
    }

    let mut inspect_bytes = 0usize;
    match median_ms(repeat, || {
        eng.scene_inspect_json().map(|s| {
            inspect_bytes = s.len();
        })
    }) {
        Ok(ms) => {
            report.add(Metric::ms("scene", "scene_inspect", round3(ms)).at_most(0.5));
            report.add(Metric::bytes(
                "scene",
                "scene_inspect_bytes",
                inspect_bytes as f64,
            ));
        }
        Err(e) => report.add(Metric::skipped("scene", "scene_inspect", e)),
    }

    measure_snapshots(eng, out_dir, "scene", report);

    if !gpu {
        report.add(Metric::skipped(
            "scene",
            "gpu_renders",
            "GPU benchmarks disabled (default); pass --gpu when the GPU is free",
        ));
        return;
    }

    let mut dispatch = BenchDispatch::new();
    if warm_up(eng, &mut dispatch, out_dir, report, "scene") {
        measure_previews(eng, &mut dispatch, out_dir, "scene", report);
        measure_animation(
            eng,
            &mut dispatch,
            out_dir,
            "scene",
            SCENE_ANIM_FRAMES,
            report,
        );
        measure_contact_sheets(eng, &mut dispatch, out_dir, "scene", report);
        if heavy {
            measure_heavy_sequence(eng, &mut dispatch, out_dir, report);
        } else {
            report.add(Metric::skipped(
                "scene",
                "anim_16f_1080p_12spp",
                "pass --heavy to render the 16-frame 1080p 12spp sequence",
            ));
        }
    }
}

pub fn measure_cycles(eng: &mut NativeEngine, out_dir: &Path, report: &mut Report) {
    let mut dispatch = BenchDispatch::new();
    for (device, first_name, warm_name) in [
        ("OPTIX", "optix_first", "optix_warm"),
        ("CUDA", "cuda_first", "cuda_warm"),
        ("HIP", "hip_first", "hip_warm"),
        ("METAL", "metal_first", "metal_warm"),
        ("ONEAPI", "oneapi_first", "oneapi_warm"),
    ] {
        let (_, device_json) =
            match ba_commands::handlers::render::activate_cycles_device(eng, device) {
                Ok(v) => v,
                Err(e) => {
                    report.add(Metric::skipped(
                        "cycles",
                        first_name,
                        format!("{device} device setup failed: {e}"),
                    ));
                    continue;
                }
            };
        let cp = eng.checkpoint();
        let _ = eng.rna_set_str("scene.cycles.device", "GPU");
        let path = out_dir.join(format!("cycles_{}.png", device.to_ascii_lowercase()));
        let mut times = Vec::with_capacity(2);
        let mut last_bytes = 0u64;
        let mut err_msg = None;
        for _ in 0..2 {
            match dispatch.dispatch(
                eng,
                "render.frame",
                &json!({
                    "path": path.to_string_lossy(),
                    "engine": CYCLES,
                    "frame": 1,
                    "width": PREVIEW_W,
                    "height": PREVIEW_H,
                    "samples": 8,
                    "attach": "none",
                }),
            ) {
                Ok(result) => {
                    let render_ms = result
                        .get("render_ms")
                        .or_else(|| result.get("elapsed_ms"))
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0);
                    times.push(render_ms);
                    last_bytes = result.get("bytes").and_then(Value::as_u64).unwrap_or(0);
                }
                Err(e) => {
                    err_msg = Some(e.to_string());
                    break;
                }
            }
        }
        let _ = eng.restore(&cp);
        match (err_msg, times.as_slice()) {
            (None, [first, warm, ..]) => {
                let stats = compute_image_stats(&path)
                    .map(|s| format!("mean_luma={:.3} is_blank={}", s.mean_luma, s.is_blank))
                    .unwrap_or_else(|e| format!("stats unavailable: {e}"));
                let dev_note = summarize_device(&device_json);
                report.add(
                    Metric::ms("cycles", first_name, round3(*first))
                        .with_note(format!("first 320x180 8spp; device={dev_note}")),
                );
                report.add(
                    Metric::ms("cycles", warm_name, round3(*warm))
                        .at_most(3000.0)
                        .with_note(format!(
                            "warm persistent 320x180 8spp; {stats}; device={dev_note}"
                        )),
                );
                if last_bytes == 0 {
                    report.note(format!("cycles {device}: render produced no PNG bytes"));
                }
            }
            (Some(e), _) => report.add(Metric::skipped(
                "cycles",
                first_name,
                format!("{device} render failed: {e}"),
            )),
            _ => report.add(Metric::skipped("cycles", first_name, "no render result")),
        }
    }
}

/// CPU-only transport cost: a full JSON request/response round trip over a local
/// socket, exactly the framing the `ba` CLI and `ba-daemon` use. Process
/// startup is measured by the RS-16 CLI tests.
pub fn measure_ipc(repeat: usize, report: &mut Report) {
    let iterations = (repeat.max(5) * 20).max(100);
    let request = Request {
        id: Some("bench".into()),
        cmd: "scene.inspect".into(),
        params: json!({"limit": 20, "include_bounds": true}),
        token: None,
        protocol: PROTOCOL_VERSION,
        extensions: None,
    };
    let small = Response::ok(
        Some("bench".into()),
        json!({"objects": 30, "truncated": false}),
        0.05,
    );
    match ipc_samples(&request, &small, iterations) {
        Ok(samples) => report.add(
            Metric::us("ipc", "cli_daemon_round_trip", round3(median(samples)))
                .at_most(1500.0)
                .with_note(format!(
                    "{iterations} length-prefixed request/response frames over a local socket pair"
                )),
        ),
        Err(e) => report.add(Metric::skipped("ipc", "cli_daemon_round_trip", e)),
    }

    // ~22 KB response: the measured size of scene.inspect on one 122-object example scene.
    let objects: Vec<Value> = (0..122)
        .map(|i| {
            json!({
                "name": format!("Obj_{i:03}"),
                "type": "MESH",
                "loc": [i as f64 * 0.01, 0.0, 0.5],
                "rot": [0.0, 0.0, 0.0],
                "scale": [1.0, 1.0, 1.0],
                "parent": Value::Null,
                "materials": ["Base", "Detail"],
                "modifiers": ["SUBSURF", "DISPLACE"],
                "custom_props": {"amount": 0.5},
                "bounds": [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0]
            })
        })
        .collect();
    let large = Response::ok(
        Some("bench".into()),
        json!({"objects": objects, "materials": 58, "world": "World"}),
        0.25,
    );
    let bytes = serde_json::to_vec(&large).map(|v| v.len()).unwrap_or(0);
    match ipc_samples(&request, &large, iterations.min(100)) {
        Ok(samples) => report.add(
            Metric::us("ipc", "cli_daemon_round_trip_22kb", round3(median(samples))).with_note(
                format!(
                    "122-object response, {} bytes; no target (the 1.5 ms target is for session.ping)",
                    crate::report::format_bytes(bytes as f64)
                ),
            ),
        ),
        Err(e) => report.add(Metric::skipped("ipc", "cli_daemon_round_trip_22kb", e)),
    }
}

/// Measure full end-to-end fresh-connection and full CLI process invocation
/// (spawn `ba`, connect, `session.ping`, exit) against a real warm GPU-free `ba-daemon`.
pub fn measure_cli_e2e(repeat: usize, report: &mut Report) {
    let Ok(exe) = std::env::current_exe() else {
        report.add(Metric::skipped(
            "ipc",
            "cli_process_ping",
            "current_exe unavailable",
        ));
        return;
    };
    let Some(bin_dir) = exe.parent() else {
        report.add(Metric::skipped(
            "ipc",
            "cli_process_ping",
            "binary directory unavailable",
        ));
        return;
    };
    let suffix = std::env::consts::EXE_SUFFIX;
    let ba_bin = bin_dir.join(format!("ba{suffix}"));
    let daemon_bin = bin_dir.join(format!("ba-daemon{suffix}"));
    if !ba_bin.is_file() || !daemon_bin.is_file() {
        report.add(Metric::skipped(
            "ipc",
            "cli_process_ping",
            format!(
                "sibling ba / ba-daemon binaries not found in {}",
                bin_dir.display()
            ),
        ));
        return;
    }

    let rt_base = std::env::temp_dir().join(format!("ba-bench-cli-{}", std::process::id()));
    let rt_dir = rt_base.join("baku");
    let _ = std::fs::remove_dir_all(&rt_base);
    if let Err(e) = std::fs::create_dir_all(&rt_dir) {
        report.add(Metric::skipped(
            "ipc",
            "cli_process_ping",
            format!("mkdir: {e}"),
        ));
        return;
    }

    let start = std::process::Command::new(&ba_bin)
        .args(["--session", "bench", "daemon", "start"])
        .env("BAKU_RUNTIME_DIR", &rt_dir)
        .env("BAKU_DAEMON_BIN", &daemon_bin)
        .env("BAKU_GPU", "0")
        .output();
    let start_ok = matches!(&start, Ok(o) if o.status.success());
    if !start_ok {
        let _ = std::fs::remove_dir_all(&rt_dir);
        report.add(Metric::skipped(
            "ipc",
            "cli_process_ping",
            "failed to start warm ba-daemon",
        ));
        return;
    }

    // Read session record for socket path + token so we can time fresh raw socket connects too.
    let rec_path = rt_dir.join("sessions").join("bench.json");
    let rec: Option<Value> = std::fs::read_to_string(&rec_path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok());
    let sock_path = rec
        .as_ref()
        .and_then(|v| v.get("socket_path").and_then(Value::as_str))
        .map(PathBuf::from);
    let token = rec
        .as_ref()
        .and_then(|v| v.get("token").and_then(Value::as_str))
        .map(str::to_string);

    let runs = repeat.clamp(10, 30);

    // 1. Fresh local socket connect + session.ping + close against the real warm daemon.
    if let Some(sock) = &sock_path {
        let mut conn_samples = Vec::with_capacity(runs);
        let req = Request {
            id: Some("bench-conn".into()),
            cmd: "session.ping".into(),
            params: json!({}),
            token: token.clone(),
            protocol: PROTOCOL_VERSION,
            extensions: None,
        };
        let mut ok_all = true;
        for _ in 0..2 {
            if let Ok(mut s) = connect(sock) {
                let _ = write_frame(&mut s, &req);
                let _ = read_frame::<_, Response>(&mut s);
            }
        }
        for _ in 0..runs {
            let t = Instant::now();
            match connect(sock) {
                Ok(mut s) => {
                    if write_frame(&mut s, &req).is_err() {
                        ok_all = false;
                        break;
                    }
                    match read_frame::<_, Response>(&mut s) {
                        Ok(Some(r)) if r.ok => conn_samples.push(elapsed_ms(t)),
                        _ => {
                            ok_all = false;
                            break;
                        }
                    }
                }
                Err(_) => {
                    ok_all = false;
                    break;
                }
            }
        }
        if ok_all && !conn_samples.is_empty() {
            report.add(
                Metric::ms("ipc", "fresh_conn_ping", round3(median(conn_samples)))
                    .at_most(1.0)
                    .with_note(format!(
                        "{runs} fresh connect + session.ping + close against warm ba-daemon"
                    )),
            );
        }
    }

    // 2. Full CLI process path: spawn `ba --session bench session.ping`, connect, reply, exit.
    for _ in 0..2 {
        let _ = std::process::Command::new(&ba_bin)
            .args(["--session", "bench", "session.ping"])
            .env("BAKU_RUNTIME_DIR", &rt_dir)
            .output();
    }
    let mut cli_samples = Vec::with_capacity(runs);
    let mut cli_ok = true;
    for _ in 0..runs {
        let t = Instant::now();
        let out = std::process::Command::new(&ba_bin)
            .args(["--session", "bench", "session.ping"])
            .env("BAKU_RUNTIME_DIR", &rt_dir)
            .output();
        match out {
            Ok(o) if o.status.success() => cli_samples.push(elapsed_ms(t)),
            _ => {
                cli_ok = false;
                break;
            }
        }
    }
    if cli_ok && !cli_samples.is_empty() {
        report.add(
            Metric::ms("ipc", "cli_process_ping", round3(median(cli_samples)))
                .at_most(1.5)
                .with_note(format!(
                    "{runs} full `ba --session bench session.ping` process spawns against warm ba-daemon"
                )),
        );
    } else {
        report.add(Metric::skipped(
            "ipc",
            "cli_process_ping",
            "CLI ping failed",
        ));
    }

    let _ = std::process::Command::new(&ba_bin)
        .args(["--session", "bench", "daemon", "stop"])
        .env("BAKU_RUNTIME_DIR", &rt_dir)
        .output();
    let _ = std::fs::remove_dir_all(&rt_base);
}

/// Round trips over a connected socket pair, the daemon side answering from its own thread as
/// ba-daemon does: a frame larger than the socket buffer (8 KiB on macOS) is only written while
/// the other end reads it.
fn ipc_samples(
    request: &Request,
    response: &Response,
    iterations: usize,
) -> Result<Vec<f64>, String> {
    let (cli, mut daemon) = pair().map_err(|e| e.to_string())?;
    std::thread::scope(|s| {
        let peer = s.spawn(move || -> Result<(), String> {
            for _ in 0..iterations {
                let got: Option<Request> = read_frame(&mut daemon).map_err(|e| e.to_string())?;
                if got.is_none() {
                    return Err("daemon read EOF mid-round-trip".into());
                }
                write_frame(&mut daemon, response).map_err(|e| e.to_string())?;
            }
            Ok(())
        });
        // Owns the client end, so a failure closes it and the daemon side sees EOF.
        let asked = (move || -> Result<Vec<f64>, String> {
            let mut cli = cli;
            let mut samples = Vec::with_capacity(iterations);
            for _ in 0..iterations {
                let t = Instant::now();
                write_frame(&mut cli, request).map_err(|e| e.to_string())?;
                let got: Option<Response> = read_frame(&mut cli).map_err(|e| e.to_string())?;
                if got.is_none() {
                    return Err("cli read EOF mid-round-trip".into());
                }
                samples.push(t.elapsed().as_secs_f64() * 1_000_000.0);
            }
            Ok(samples)
        })();
        let answered = peer
            .join()
            .map_err(|_| "daemon side panicked".to_string())?;
        let samples = asked?;
        answered?;
        Ok(samples)
    })
}

fn summarize_device(raw: &str) -> String {
    let mut s = raw.replace('\n', " ");
    if s.len() > 120 {
        s.truncate(120);
        s.push_str("...");
    }
    s
}

fn measure_previews(
    eng: &mut NativeEngine,
    dispatch: &mut BenchDispatch,
    out_dir: &Path,
    scene_name: &'static str,
    report: &mut Report,
) {
    let modes: [(&'static str, &'static str, &'static str, f64); 3] = [
        ("preview_workbench", "workbench", WORKBENCH, 35.0),
        ("preview_eevee_fast", "eevee_fast", EEVEE, 300.0),
        ("preview_eevee_full", "eevee_full", EEVEE, 1000.0),
    ];
    for (metric, preset, engine, target) in modes {
        let path = out_dir.join(format!("{scene_name}_{metric}.png"));
        let mut runs = Vec::with_capacity(2);
        let mut note = String::new();
        let mut failed = None;
        for _ in 0..2 {
            match dispatch.dispatch(
                eng,
                "render.frame",
                &json!({
                    "path": path.to_string_lossy(),
                    "preset": preset,
                    "frame": 1,
                    "width": PREVIEW_W,
                    "height": PREVIEW_H,
                    "samples": PREVIEW_SAMPLES,
                    "attach": "none",
                }),
            ) {
                Ok(result) => {
                    let render_ms = result
                        .get("render_ms")
                        .or_else(|| result.get("elapsed_ms"))
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0);
                    runs.push(render_ms);
                    match compute_image_stats(&path) {
                        Ok(stats) => {
                            note = format!(
                                "mean_luma={:.3} clipped={:.2}% is_blank={}",
                                stats.mean_luma, stats.clipped_pct, stats.is_blank
                            );
                        }
                        Err(e) => note = format!("stats unavailable: {e}"),
                    }
                }
                Err(e) => {
                    failed = Some(e.to_string());
                    break;
                }
            }
        }
        match (failed, runs.as_slice()) {
            (None, [first, warm, ..]) => {
                let cold_metric = match metric {
                    "preview_eevee_fast" => Some("preview_eevee_fast_cold"),
                    "preview_eevee_full" => Some("preview_eevee_full_cold"),
                    _ => None,
                };
                if let Some(cm) = cold_metric {
                    report.add(
                        Metric::ms(scene_name, cm, round3(*first))
                            .with_note(format!("cold first render; {note}")),
                    );
                }
                report.add(
                    Metric::ms(scene_name, metric, round3(*warm))
                        .at_most(target)
                        .with_note(format!("warm repeat (first={first:.1} ms); {note}")),
                );
            }
            (None, [only]) => {
                report.add(
                    Metric::ms(scene_name, metric, round3(*only))
                        .at_most(target)
                        .with_note(note),
                );
            }
            (Some(e), _) => report.add(Metric::skipped(
                scene_name,
                metric,
                format!("{engine} preview failed: {e}"),
            )),
            _ => report.add(Metric::skipped(
                scene_name,
                metric,
                "no render result returned",
            )),
        }
    }
}

fn sequence_render_ms(result: &Value, fallback_ms: f64) -> f64 {
    result
        .get("chunks")
        .and_then(Value::as_array)
        .map(|chunks| {
            chunks
                .iter()
                .filter_map(|c| c.get("elapsed_ms").and_then(Value::as_f64))
                .sum::<f64>()
        })
        .filter(|sum| *sum > 0.0)
        .or_else(|| result.get("elapsed_ms").and_then(Value::as_f64))
        .unwrap_or(fallback_ms)
}

fn with_progress_counter<T>(counter: &Arc<AtomicUsize>, f: impl FnOnce() -> T) -> T {
    let sink = Arc::clone(counter);
    let scope = Arc::new(ba_commands::handlers::jobs::JobScope::new(
        "ba-bench-anim",
        Arc::new(AtomicBool::new(false)),
        move |ev| {
            if ev.stage == "render" {
                sink.fetch_add(1, Ordering::Relaxed);
            }
        },
    ));
    ba_commands::handlers::jobs::with_job_scope(scope, f)
}

fn measure_animation(
    eng: &mut NativeEngine,
    dispatch: &mut BenchDispatch,
    out_dir: &Path,
    scene_name: &'static str,
    frames: i32,
    report: &mut Report,
) {
    let dir = out_dir.join(format!("{scene_name}_anim"));
    if let Err(e) = std::fs::create_dir_all(&dir) {
        report.add(Metric::skipped(
            scene_name,
            "anim_16f_320x180",
            format!("mkdir {} failed: {e}", dir.display()),
        ));
        return;
    }
    let counter = Arc::new(AtomicUsize::new(0));
    let cp = eng.checkpoint();
    let _ = eng.rna_set_str("scene.render.engine", EEVEE);
    let t = Instant::now();
    let result = with_progress_counter(&counter, || {
        dispatch.dispatch(
            eng,
            "render.sequence",
            &json!({
                "out_dir": dir.to_string_lossy(),
                "frame_start": 1,
                "frame_end": frames * 2 - 1,
                "frame_step": 2,

                "width": PREVIEW_W,
                "height": PREVIEW_H,
                "samples": PREVIEW_SAMPLES,
                "detail": true,
            }),
        )
    });
    let wall_ms = elapsed_ms(t);
    let _ = eng.restore(&cp);
    match result {
        Ok(res) => {
            let frames_rendered = res
                .get("frames_rendered")
                .and_then(Value::as_i64)
                .unwrap_or(0);
            if frames_rendered > 0 {
                let total_ms = sequence_render_ms(&res, wall_ms);
                let per_frame = total_ms / frames_rendered as f64;
                report.add(
                    Metric::ms(scene_name, "anim_16f_320x180", round3(per_frame))
                        .at_most(400.0)
                        .with_note(format!(
                            "{frames_rendered} frames via render.sequence; total {total_ms:.1} ms, wall {wall_ms:.1} ms"
                        )),
                );
                report.add(
                    Metric::count(
                        scene_name,
                        "anim_progress_events",
                        counter.load(Ordering::Relaxed) as f64,
                    )
                    .target(frames_rendered as f64, Comparison::AtLeast)
                    .with_note("per-frame progress callbacks delivered"),
                );
            } else {
                report.add(Metric::skipped(
                    scene_name,
                    "anim_16f_320x180",
                    format!("render.sequence rendered {frames_rendered} frames"),
                ));
            }
        }
        Err(e) => report.add(Metric::skipped(
            scene_name,
            "anim_16f_320x180",
            format!("render.sequence failed: {e}"),
        )),
    }
}

fn measure_contact_sheets(
    eng: &mut NativeEngine,
    dispatch: &mut BenchDispatch,
    out_dir: &Path,
    scene_name: &'static str,
    report: &mut Report,
) {
    // 6 tiles (frames 1,3,5,7,9,11) rendered through render.contact_sheet.
    for (metric, preset, engine, target) in [
        ("contact_sheet_6f_workbench", "workbench", WORKBENCH, 200.0),
        ("contact_sheet_6f_eevee_fast", "eevee_fast", EEVEE, 1600.0),
        ("contact_sheet_6f_eevee_full", "eevee_full", EEVEE, 2500.0),
    ] {
        let dir = out_dir.join(format!("{scene_name}_{metric}"));
        if let Err(e) = std::fs::create_dir_all(&dir) {
            report.add(Metric::skipped(
                scene_name,
                metric,
                format!("mkdir {} failed: {e}", dir.display()),
            ));
            continue;
        }
        let sheet_path = dir.join("sheet.png");
        match dispatch.dispatch(
            eng,
            "render.contact_sheet",
            &json!({
                "path": sheet_path.to_string_lossy(),
                "preset": preset,
                "frames": [1, 3, 5, 7, 9, 11],
                "tile_width": PREVIEW_W,
                "tile_height": PREVIEW_H,
                "samples": PREVIEW_SAMPLES,
                "detail": true,
            }),
        ) {
            Ok(res) => {
                let frames_rendered = res
                    .get("anim_frames_rendered")
                    .and_then(Value::as_i64)
                    .unwrap_or(0);
                let compose_ms = res
                    .get("compose_ms")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0);
                let total_ms = res
                    .get("frame_times_ms")
                    .and_then(Value::as_array)
                    .map(|arr| arr.iter().filter_map(Value::as_f64).sum::<f64>())
                    .filter(|sum| *sum > 0.0)
                    .unwrap_or_else(|| {
                        let elapsed = res
                            .get("elapsed_ms")
                            .and_then(Value::as_f64)
                            .unwrap_or(0.0);
                        (elapsed - compose_ms).max(0.0)
                    });
                report.add(
                    Metric::ms(scene_name, metric, round3(total_ms))
                        .at_most(target)
                        .with_note(format!(
                            "{frames_rendered} tiles, render only (compose {compose_ms:.1} ms)"
                        )),
                );
            }
            Err(e) => report.add(Metric::skipped(
                scene_name,
                metric,
                format!("{engine} contact-sheet render failed: {e}"),
            )),
        }
    }
}

fn measure_heavy_sequence(
    eng: &mut NativeEngine,
    dispatch: &mut BenchDispatch,
    out_dir: &Path,
    report: &mut Report,
) {
    let dir = out_dir.join("scene_anim_1080p");
    if let Err(e) = std::fs::create_dir_all(&dir) {
        report.add(Metric::skipped(
            "scene",
            "anim_16f_1080p_12spp",
            format!("mkdir {} failed: {e}", dir.display()),
        ));
        return;
    }
    let cp = eng.checkpoint();
    let _ = eng.rna_set_str("scene.render.engine", EEVEE);
    let t = Instant::now();
    let result = dispatch.dispatch(
        eng,
        "render.sequence",
        &json!({
            "out_dir": dir.to_string_lossy(),
            "frame_start": 1,
            "frame_end": 31,
            "frame_step": 2,

            "width": 1920,
            "height": 1080,
            "samples": 12,
            "detail": true,
        }),
    );
    let wall_ms = elapsed_ms(t);
    let _ = eng.restore(&cp);
    match result {
        Ok(res) => {
            let frames_rendered = res
                .get("frames_rendered")
                .and_then(Value::as_i64)
                .unwrap_or(0);
            if frames_rendered > 0 {
                let total_ms = sequence_render_ms(&res, wall_ms);
                report.add(
                    Metric::ms(
                        "scene",
                        "anim_16f_1080p_12spp",
                        round3(total_ms / frames_rendered as f64),
                    )
                    .at_most(600.0)
                    .with_note(format!(
                        "{frames_rendered} frames via render.sequence; total {total_ms:.0} ms"
                    )),
                );
            } else {
                report.add(Metric::skipped(
                    "scene",
                    "anim_16f_1080p_12spp",
                    format!("rendered {frames_rendered} frames"),
                ));
            }
        }
        Err(e) => report.add(Metric::skipped(
            "scene",
            "anim_16f_1080p_12spp",
            format!("render failed: {e}"),
        )),
    }
}

fn measure_snapshots(
    eng: &mut NativeEngine,
    out_dir: &Path,
    scene_name: &'static str,
    report: &mut Report,
) {
    let dir = snapshot_dir(out_dir);
    if let Err(e) = std::fs::create_dir_all(&dir) {
        report.add(Metric::skipped(
            scene_name,
            "snapshot_save",
            format!("snapshot dir {} unavailable: {e}", dir.display()),
        ));
        return;
    }
    let name = if scene_name == "scene" {
        "scene"
    } else {
        "toy"
    };
    let path = dir.join(format!("{name}.blend"));

    let t = Instant::now();
    match eng.file_save_exact(&path) {
        Ok(bytes) => {
            let save_ms = elapsed_ms(t);
            report.add(
                Metric::ms(scene_name, "snapshot_save", round3(save_ms)).with_note(format!(
                    "{name}.blend via file_save_exact (scratch dir), {} bytes",
                    bytes
                )),
            );
            let t = Instant::now();
            match eng.file_open_copy(&path) {
                Ok(count) => report.add(
                    Metric::ms(scene_name, "snapshot_restore", round3(elapsed_ms(t)))
                        .with_note(format!("reopened snapshot with {count} objects")),
                ),
                Err(e) => report.add(Metric::skipped(
                    scene_name,
                    "snapshot_restore",
                    format!("reopening snapshot failed: {e}"),
                )),
            }
        }
        Err(e) => report.add(Metric::skipped(
            scene_name,
            "snapshot_save",
            format!("save to {} failed: {e}", path.display()),
        )),
    }

    let _ = std::fs::remove_file(&path);
    let _ = std::fs::remove_dir(&dir);
}

fn snapshot_dir(_out_dir: &Path) -> PathBuf {
    scratch_dir().join(format!("ba-bench-{}", std::process::id()))
}

fn warm_up(
    eng: &mut NativeEngine,
    dispatch: &mut BenchDispatch,
    out_dir: &Path,
    report: &mut Report,
    scene_name: &'static str,
) -> bool {
    let mut ok = true;
    for (engine, slug, preset, metric) in [
        (WORKBENCH, "workbench", "workbench", "warmup_workbench"),
        (EEVEE, "eevee", "eevee_fast", "warmup_eevee"),
    ] {
        let path = out_dir.join(format!("{scene_name}_warm_{slug}.png"));
        if let Err(e) = dispatch.dispatch(
            eng,
            "render.frame",
            &json!({
                "path": path.to_string_lossy(),
                "preset": preset,
                "frame": 1,
                "width": 160,
                "height": 90,
                "samples": 1,
                "attach": "none",
            }),
        ) {
            report.add(Metric::skipped(
                scene_name,
                metric,
                format!("{engine} warm-up failed: {e}"),
            ));
            ok = false;
        }
    }
    ok
}

fn median_ms<F>(repeat: usize, mut f: F) -> Result<f64, String>
where
    F: FnMut() -> Result<(), ShimError>,
{
    let runs = repeat.max(1);
    let mut samples = Vec::with_capacity(runs);
    for _ in 0..runs {
        let t = Instant::now();
        f().map_err(|e| e.to_string())?;
        samples.push(elapsed_ms(t));
    }
    Ok(median(samples))
}

pub fn median(mut samples: Vec<f64>) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = samples.len() / 2;
    if samples.len().is_multiple_of(2) {
        (samples[mid - 1] + samples[mid]) / 2.0
    } else {
        samples[mid]
    }
}

fn elapsed_ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use ba_core::dom::{BA_ERR_BLENDER, RNA_ERROR};

    #[test]
    fn median_handles_odd_even_and_empty() {
        assert_eq!(median(vec![]), 0.0);
        assert_eq!(median(vec![3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(vec![4.0, 1.0, 3.0, 2.0]), 2.5);
    }

    #[test]
    fn progress_callback_counts_events() {
        let counter = Arc::new(AtomicUsize::new(0));
        with_progress_counter(&counter, || {
            ba_commands::handlers::jobs::render_frame_done(1, 1, 4, 0.25);
            ba_commands::handlers::jobs::render_frame_done(2, 2, 4, 0.5);
        });
        assert_eq!(counter.load(Ordering::Relaxed), 2);
        // Outside a job scope, progress events are ignored safely.
        ba_commands::handlers::jobs::render_frame_done(3, 3, 4, 0.75);
        assert_eq!(counter.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn median_ms_propagates_errors() {
        let mut calls = 0;
        let result = median_ms(2, || {
            calls += 1;
            Err(ShimError::new(BA_ERR_BLENDER, RNA_ERROR, "boom".into()))
        });
        assert!(result.is_err());
        assert_eq!(calls, 1);
    }

    #[test]
    fn ipc_round_trip_is_clean_and_measured() {
        let mut report = Report::default();
        measure_ipc(1, &mut report);
        let small = report
            .metrics
            .iter()
            .find(|m| m.name == "cli_daemon_round_trip")
            .expect("small round-trip metric");
        assert!(small.value.unwrap() > 0.0);
        assert_eq!(small.status(), crate::report::Status::Pass);
        let large = report
            .metrics
            .iter()
            .find(|m| m.name == "cli_daemon_round_trip_22kb")
            .expect("large round-trip metric");
        assert!(large.value.unwrap() >= small.value.unwrap());
    }

    #[test]
    fn workbench_render_dispatch_frame_sheet_and_sequence() {
        let mut eng = NativeEngine::init_default(false).expect("CPU engine init");
        let out = std::env::temp_dir().join(format!(
            "ba_bench_wb_test_{}_{}",
            std::process::id(),
            BENCH_SESSION_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&out).expect("temp dir");
        let build = scene::build_toy_scene(&mut eng).expect("toy scene build");
        assert!(build.object_count >= 24);

        let mut dispatch = BenchDispatch::new();

        // 1. render.frame (workbench)
        let frame_path = out.join("frame.png");
        let frame_res = dispatch
            .dispatch(
                &mut eng,
                "render.frame",
                &json!({
                    "path": frame_path.to_string_lossy(),
                    "preset": "workbench",
                    "frame": 1,
                    "width": 160,
                    "height": 90,
                    "samples": 2,
                    "attach": "none",
                }),
            )
            .expect("workbench render.frame");
        assert!(frame_res["bytes"].as_u64().unwrap_or(0) > 0);
        let stats = compute_image_stats(&frame_path).expect("decode rendered PNG");
        assert_eq!((stats.width, stats.height), (160, 90));
        assert!(!stats.is_blank, "toy scene workbench render should not be blank");

        // 2. render.contact_sheet (workbench)
        let sheet_path = out.join("sheet.png");
        let sheet_res = dispatch
            .dispatch(
                &mut eng,
                "render.contact_sheet",
                &json!({
                    "path": sheet_path.to_string_lossy(),
                    "preset": "workbench",
                    "frames": [1, 3],
                    "tile_width": 160,
                    "tile_height": 90,
                    "samples": 2,
                    "detail": true,
                }),
            )
            .expect("workbench render.contact_sheet");
        assert_eq!(sheet_res["anim_frames_rendered"].as_i64(), Some(2));
        assert!(sheet_path.is_file());

        // 3. render.sequence (workbench) + progress counter
        let seq_dir = out.join("seq");
        eng.rna_set_str("scene.render.engine", WORKBENCH)
            .expect("set workbench engine");
        let counter = Arc::new(AtomicUsize::new(0));
        let seq_res = with_progress_counter(&counter, || {
            dispatch.dispatch(
                &mut eng,
                "render.sequence",
                &json!({
                    "out_dir": seq_dir.to_string_lossy(),
                    "frame_start": 1,
                    "frame_end": 3,
                    "frame_step": 2,

                    "width": 160,
                    "height": 90,
                    "detail": true,
                }),
            )
        })
        .expect("workbench render.sequence");
        assert_eq!(seq_res["frames_rendered"].as_i64(), Some(2));
        assert_eq!(counter.load(Ordering::Relaxed), 2);

        let _ = std::fs::remove_dir_all(&out);
    }

    /// GPU smoke test. Ignored by default so a busy RTX 5090 is never touched by
    /// `cargo test`; run it after training with:
    /// `cargo test -p ba-bench -- --ignored`.
    #[test]
    #[ignore = "needs GPU; run after training"]
    fn gpu_toy_benchmark_smoke() {
        let mut eng = NativeEngine::init_default(true).expect("GPU init failed");
        let out = std::env::temp_dir().join(format!("ba_bench_gpu_smoke_{}", std::process::id()));
        std::fs::create_dir_all(&out).expect("temp dir");
        let build = scene::build_toy_scene(&mut eng).expect("toy scene build");
        assert!(build.object_count >= 24);
        let path = out.join("gpu_smoke.png");
        let mut dispatch = BenchDispatch::new();
        let result = dispatch
            .dispatch(
                &mut eng,
                "render.frame",
                &json!({
                    "path": path.to_string_lossy(),
                    "preset": "workbench",
                    "frame": 1,
                    "width": 160,
                    "height": 90,
                    "samples": 2,
                    "attach": "none",
                }),
            )
            .expect("workbench render");
        assert!(result["bytes"].as_u64().unwrap_or(0) > 0);
        let stats = compute_image_stats(&path).expect("decode rendered PNG");
        assert_eq!((stats.width, stats.height), (160, 90));
        drop(eng);
        let _ = std::fs::remove_dir_all(&out);
    }
}
