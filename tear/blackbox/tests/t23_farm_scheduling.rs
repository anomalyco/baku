//! T23: Baku Farm scheduling black-box tests (distributed render, chunk sizing,
//! worker pinning, foreground yield, SIGKILL recovery, cancellation/resume,
//! remote run). Zero internal Baku crate imports; real `ba`/`ba-daemon` only.
#![cfg(unix)]

use ba_tear_bb::locks::is_flock_held;
use ba_tear_bb::oracles::{ImageStats, file_sha256, image_diff, read_blend, read_exr, read_image};
use ba_tear_bb::sync::wait_until_some;
use ba_tear_bb::{
    Bins, CmdOut, Daemon, DaemonOpts, ErrorCode, FarmCluster, FarmNode, Sandbox, bb_property,
    require_blood, require_cycles, run_command,
};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tear_pbt::prelude::*;

const SCENE_SCRIPT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    s.sky(0.08, 0.12, 0.18)?
    let mat = s.material("Mat", baku.pbr(0.8, 0.25, 0.2, 0.1, 0.4))?
    let b = s.box("Cube", 1.2, 1.2, 1.2)?.at(0.0, 0.0, 0.6)?.mat(mat)?
    let _ = b.key_loc(0u32, -0.8, 0.0, 0.6)?
    let _ = b.key_loc(11u32, 0.8, 0.0, 0.6)?
    let _ = s.light(baku.point(500.0, 0.1).at(2.0, -2.0, 3.0))?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "Cam",
        camera: baku.camera(42.0).at(0.0, -4.5, 1.8).look_at(0.0, 0.0, 0.6),
    })?
}
"#;

const REMOTE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    std.sys.Stdio.write_out(std.bytes.of_str("T23_REMOTE_OK\n")) ?? ()
    s.render_engine("CYCLES")?
    let x = baku.arg_f32("x", 0.0)
    s.sky(0.08, 0.12, 0.18)?
    let mat = s.material("Mat", baku.pbr(0.7, 0.3, 0.2, 0.1, 0.4))?
    let _ = s.box("Cube", 1.0, 1.0, 1.0)?.at(x, 0.0, 0.5)?.mat(mat)?
    let _ = s.light(baku.point(500.0, 0.1).at(2.0, -2.0, 3.0))?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "Cam",
        camera: baku.camera(50.0).at(3.0, -3.0, 2.5).look_at(0.0, 0.0, 0.5),
    })?
}
"#;

fn path_str(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

fn ok_json(out: &CmdOut, prop: &str) -> Value {
    out.assert_ok(prop);
    match out.result() {
        Ok(value) => value,
        Err(error) => panic!(
            "{prop}: stdout is not a JSON result: {error:#}\n{}",
            out.summary()
        ),
    }
}

fn err_envelope(out: &CmdOut, prop: &str, code: &str, exit: i32) -> Value {
    out.assert_exit(prop, exit);
    let value = match out.err_json() {
        Ok(value) => value,
        Err(error) => panic!(
            "{prop}: stderr is not a JSON error envelope: {error:#}\n{}",
            out.summary()
        ),
    };
    assert_eq!(
        value.pointer("/error/code").and_then(Value::as_str),
        Some(code),
        "{prop}: error code envelope: {value}"
    );
    assert!(
        value
            .pointer("/error/fix_hint")
            .and_then(Value::as_str)
            .is_some_and(|hint| !hint.is_empty()),
        "{prop}: error envelope must carry a fix_hint: {value}"
    );
    value
}

fn farm_worker<'a>(status: &'a Value, id: &str) -> Option<&'a Value> {
    status
        .pointer("/farm/workers")
        .and_then(Value::as_array)?
        .iter()
        .find(|worker| worker.get("id").and_then(Value::as_str) == Some(id))
}

fn wait_farm_job<F>(
    home: &FarmNode,
    timeout: Duration,
    desc: &str,
    prop: &str,
    mut pred: F,
) -> Value
where
    F: FnMut(&Value) -> bool,
{
    wait_until_some(timeout, Duration::from_millis(40), desc, || {
        let status = home.status().ok()?;
        let jobs = status.pointer("/farm/jobs").and_then(Value::as_array)?;
        jobs.iter().find(|job| pred(job)).cloned()
    })
    .unwrap_or_else(|error| panic!("{prop}: {desc}: {error:#}\n{}", home.dump_logs()))
}

fn wait_distributed_job(
    cluster: &FarmCluster,
    session: &str,
    total: u64,
    prop: &str,
) -> Value {
    let job = wait_farm_job(
        &cluster.home,
        Duration::from_secs(55),
        "distributed farm job complete",
        prop,
        |job| {
            job["session"] == json!(session)
                && job["total"] == json!(total)
                && job["stage"] == json!("complete")
                && job["verified"] == json!(total)
        },
    );
    let home_frames = job["home_frames"].as_u64().unwrap_or(u64::MAX);
    let lanes = job["lanes"].as_array().cloned().unwrap_or_default();
    let mut remote_verified = 0u64;
    let mut lane_sum = 0u64;
    for lane in &lanes {
        let verified = lane["verified"].as_u64().unwrap_or(0);
        lane_sum += verified;
        let id = lane["id"].as_str().unwrap_or("");
        if cluster.worker_ids.iter().any(|worker| worker == id) {
            remote_verified += verified;
        }
    }
    assert_eq!(
        home_frames + lane_sum,
        total,
        "{prop}: verified + home_frames must partition total: {job}"
    );
    assert!(
        home_frames < total,
        "{prop}: distributed job must not run entirely on home: {job}"
    );
    assert!(
        remote_verified > 0,
        "{prop}: remote worker lanes must verify frames: {job}"
    );
    job
}

fn farm_job_count<F>(home: &FarmNode, mut pred: F) -> usize
where
    F: FnMut(&Value) -> bool,
{
    home.status()
        .ok()
        .and_then(|status| {
            status
                .pointer("/farm/jobs")
                .and_then(Value::as_array)
                .map(|jobs| jobs.iter().filter(|job| pred(job)).count())
        })
        .unwrap_or(0)
}

fn wait_pinned_frame_job(
    cluster: &FarmCluster,
    session: &str,
    worker_id: &str,
    prop: &str,
) -> Value {
    wait_farm_job(
        &cluster.home,
        Duration::from_secs(20),
        "pinned frame farm job",
        prop,
        |job| {
            job["session"] == json!(session)
                && job["total"] == json!(1)
                && job["stage"] == json!("complete")
                && job["verified"] == json!(1)
                && job["home_frames"] == json!(0)
                && job["lanes"].as_array().is_some_and(|lanes| {
                    lanes.iter().any(|lane| {
                        lane["id"] == json!(worker_id) && lane["verified"] == json!(1)
                    })
                })
        },
    )
}

fn check_png(path: &Path, width: u32, height: u32, prop: &str) -> ImageStats {
    let stats = read_image(path)
        .unwrap_or_else(|error| panic!("{prop}: {} is not a valid PNG: {error:#}", path.display()));
    assert_eq!(
        (stats.width, stats.height),
        (width, height),
        "{prop}: {} dimensions",
        path.display()
    );
    assert!(
        stats.mean_luma > 0.1,
        "{prop}: {} is blank/black (mean_luma={})",
        path.display(),
        stats.mean_luma
    );
    assert!(
        stats.luma_stddev > 1.0,
        "{prop}: {} has no image variance (stddev={})",
        path.display(),
        stats.luma_stddev
    );
    stats
}

fn check_exr(path: &Path, width: usize, height: usize, prop: &str) {
    let info = read_exr(path)
        .unwrap_or_else(|error| panic!("{prop}: {} is not a valid EXR: {error:#}", path.display()));
    assert_eq!(
        (info.width, info.height),
        (width, height),
        "{prop}: {} EXR dimensions",
        path.display()
    );
    assert!(
        !info.channels.is_empty(),
        "{prop}: {} EXR has no channels",
        path.display()
    );
    for (name, channel) in &info.channels {
        assert_eq!(channel.nan_count, 0, "{prop}: EXR channel {name} has NaN");
        assert_eq!(channel.inf_count, 0, "{prop}: EXR channel {name} has Inf");
    }
    assert!(
        info.channels
            .values()
            .any(|channel| channel.max > 0.0 && channel.nonzero_count > 0),
        "{prop}: {} EXR beauty channel is all zero",
        path.display()
    );
}

type ExrTestLayer = exr::prelude::Layer<exr::prelude::AnyChannels<exr::prelude::FlatSamples>>;

fn exr_test_layer(name: Option<&str>, origin: [i32; 2], data: [u32; 2]) -> ExrTestLayer {
    use exr::prelude::{
        AnyChannel, AnyChannels, Encoding, FlatSamples, Layer, LayerAttributes, SmallVec, Text,
        Vec2,
    };
    let count = (data[0] as usize) * (data[1] as usize);
    let mut channels: SmallVec<[AnyChannel<FlatSamples>; 4]> = SmallVec::new();
    for channel in ["R", "G", "B", "A"] {
        channels.push(AnyChannel::new(
            Text::from(channel),
            FlatSamples::F32(vec![0.5; count]),
        ));
    }
    let mut attributes = match name {
        Some(name) => LayerAttributes::named(Text::from(name)),
        None => LayerAttributes::default(),
    };
    attributes.layer_position = Vec2(origin[0], origin[1]);
    Layer::new(
        (data[0] as usize, data[1] as usize),
        attributes,
        Encoding::SMALL_LOSSLESS,
        AnyChannels::sort(channels),
    )
}

fn exr_test_bytes(display: [u32; 2], layers: Vec<ExrTestLayer>) -> Vec<u8> {
    use exr::prelude::{Image, ImageAttributes, IntegerBounds, WritableImage};
    let attributes = ImageAttributes::new(IntegerBounds::from_dimensions((
        display[0] as usize,
        display[1] as usize,
    )));
    let mut buf = std::io::Cursor::new(Vec::new());
    if layers.len() == 1 {
        let layer = layers.into_iter().next().expect("single EXR test layer");
        Image {
            attributes,
            layer_data: layer,
        }
        .write()
        .to_buffered(&mut buf)
        .expect("encode single-layer EXR");
    } else {
        Image::from_layers(attributes, layers)
            .write()
            .to_buffered(&mut buf)
            .expect("encode multipart EXR");
    }
    buf.into_inner()
}

fn check_multilayer_exr(path: &Path, width: usize, height: usize, min_layers: usize, prop: &str) {
    let info = read_exr(path)
        .unwrap_or_else(|error| panic!("{prop}: {} is not a valid EXR: {error:#}", path.display()));
    assert_eq!(
        (info.width, info.height),
        (width, height),
        "{prop}: {} EXR dimensions",
        path.display()
    );
    assert!(
        info.layer_count >= min_layers,
        "{prop}: {} EXR has {} layers, expected at least {min_layers}",
        path.display(),
        info.layer_count
    );
    let mut combined_seen = false;
    for (name, channel) in &info.channels {
        assert!(
            name.contains('.'),
            "{prop}: EXR channel {name} is not in a named layer"
        );
        assert_eq!(channel.nan_count, 0, "{prop}: EXR channel {name} has NaN");
        if name.contains("Combined") {
            combined_seen = true;
            assert_eq!(channel.inf_count, 0, "{prop}: EXR channel {name} has Inf");
        }
    }
    assert!(combined_seen, "{prop}: multilayer EXR has no Combined layer");
}

fn farm_verify(sb: &Sandbox, dims: [u32; 2], payload: &[u8]) -> CmdOut {
    let mut stdin = Vec::with_capacity(8 + payload.len());
    for dim in dims {
        stdin.extend_from_slice(&dim.to_be_bytes());
    }
    stdin.extend_from_slice(payload);
    let mut cmd = sb.daemon_cmd();
    cmd.arg("--farm-verify");
    run_command(cmd, Some(&stdin), Duration::from_secs(30)).expect("spawn ba-daemon --farm-verify")
}

fn assert_farm_verify_rejected(sb: &Sandbox, label: &str, dims: [u32; 2], payload: &[u8]) {
    let out = farm_verify(sb, dims, payload);
    assert_eq!(
        out.signal(),
        None,
        "{label}: ba-daemon --farm-verify must exit without a signal\n{}",
        out.summary()
    );
    assert!(
        matches!(out.code, Some(code) if code != 0),
        "{label}: ba-daemon --farm-verify must exit non-zero\n{}",
        out.summary()
    );
    assert!(
        out.stdout_bytes.is_empty(),
        "{label}: ba-daemon --farm-verify published {} bytes for an invalid frame\n{}",
        out.stdout_bytes.len(),
        out.summary()
    );
    assert!(
        !out.stderr.contains("panicked at") && !out.stdout.contains("panicked at"),
        "{label}: ba-daemon --farm-verify panicked on an invalid frame\n{}",
        out.summary()
    );
}

fn dir_entries(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = match fs::read_dir(dir) {
        Ok(entries) => entries
            .flatten()
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .collect(),
        Err(_) => Vec::new(),
    };
    names.sort();
    names
}

fn assert_no_temp(entries: &[String], prop: &str) {
    for name in entries {
        assert!(
            !name.contains(".part") && !name.ends_with(".tmp") && !name.starts_with(".tmp"),
            "{prop}: stray temporary file {name}"
        );
    }
}

fn frame_names(frames: &[i32], extension: &str) -> Vec<String> {
    let mut names: Vec<String> = frames
        .iter()
        .map(|frame| format!("frame_{frame:04}.{extension}"))
        .collect();
    names.sort();
    names
}

fn assert_files(dir: &Path, expected: &[String], prop: &str) {
    let entries = dir_entries(dir);
    assert_no_temp(&entries, prop);
    assert!(
        !entries.iter().any(|name| name == ".baku-farm-resume.bin"),
        "{prop}: resume sidecar survived completion in {}: {entries:?}",
        dir.display()
    );
    assert_eq!(
        entries,
        expected,
        "{prop}: output set in {}",
        dir.display()
    );
}

fn cluster_and_scene_with(
    label: &str,
    workers: usize,
    bins: Option<Bins>,
    session: &str,
    prop: &str,
) -> FarmCluster {
    let cluster = match bins {
        Some(bins) => FarmCluster::with_config(
            label,
            workers,
            json!({"loopback": true, "device": "CPU"}),
            Some(bins),
        ),
        None => FarmCluster::new(label, workers),
    }
    .unwrap_or_else(|error| panic!("{prop}: create farm cluster: {error:#}"));
    cluster
        .pair_all(session, Duration::from_secs(90))
        .unwrap_or_else(|error| {
            panic!(
                "{prop}: pair farm workers: {error:#}\n{}",
                cluster.home.dump_logs()
            )
        });
    let out = cluster
        .home
        .sb
        .run_blood(session, SCENE_SCRIPT, &["--no-qa"])
        .unwrap_or_else(|error| panic!("{prop}: run Blood scene: {error:#}"));
    out.assert_ok(prop);
    cluster
}

fn slow_cycles_bins(real: &Path, delay_ms: u32, tag: &str) -> (tempfile::TempDir, Bins) {
    let dir = tempfile::tempdir().expect("tempdir for cycles wrapper");
    let path = dir.path().join(format!("slow-cycles-{tag}.sh"));
    let seconds = format!("{:.3}", f64::from(delay_ms) / 1000.0);
    let body = format!(
        "#!/bin/sh\ncase \"$1\" in --version|--help) exec '{}' \"$@\" ;; esac\nsleep {seconds}\nexec '{}' \"$@\"\n",
        real.display(),
        real.display()
    );
    fs::write(&path, body).expect("write cycles wrapper");
    let mut permissions = fs::metadata(&path).expect("stat cycles wrapper").permissions();
    permissions.set_mode(0o755);
    fs::set_permissions(&path, permissions).expect("chmod cycles wrapper");
    let mut bins = Bins::locate().expect("locate bins").clone();
    bins.cycles_worker = Some(path);
    (dir, bins)
}

fn runtime_pids(runtime: &Path) -> Vec<u32> {
    let needle = format!("BAKU_RUNTIME_DIR={}", runtime.display());
    let Ok(entries) = fs::read_dir("/proc") else {
        return Vec::new();
    };
    let mut pids = Vec::new();
    for entry in entries.flatten() {
        let Some(pid) = entry
            .file_name()
            .to_str()
            .and_then(|name| name.parse::<u32>().ok())
        else {
            continue;
        };
        let Ok(environ) = fs::read(entry.path().join("environ")) else {
            continue;
        };
        if environ
            .split(|byte| *byte == 0)
            .any(|pair| pair == needle.as_bytes())
        {
            pids.push(pid);
        }
    }
    pids
}

fn pid_cmdline(pid: u32) -> String {
    fs::read(format!("/proc/{pid}/cmdline"))
        .map(|bytes| String::from_utf8_lossy(&bytes).replace('\0', " "))
        .unwrap_or_default()
}

/// P-BB-23-2: `chunk_size` is not a public knob on CLI or daemon RPC; both
/// reject it with VALIDATION_ERROR (exit 2) and write no output files.
#[test]
fn p_bb_23_2_chunk_size_is_rejected_and_not_public() {
    let sandbox = Sandbox::new("t23-chunk-reject").expect("sandbox");
    let cli_out = sandbox.path("chunk-cli-out");
    let cli_out_s = path_str(&cli_out);
    let args = [
        "render.sequence",
        "--out_dir",
        cli_out_s.as_str(),
        "--frame_start",
        "0",
        "--frame_end",
        "1",
        "--chunk_size",
        "2",
    ];
    let out = sandbox
        .ba_session("film", &args)
        .expect("run render.sequence with --chunk_size");
    let envelope = err_envelope(&out, "P-BB-23-2", "VALIDATION_ERROR", 2);
    assert!(
        envelope.to_string().contains("chunk_size"),
        "P-BB-23-2: CLI chunk_size rejection must name the knob: {envelope}"
    );
    assert!(
        dir_entries(&cli_out).is_empty(),
        "P-BB-23-2: rejected CLI chunk_size wrote output files"
    );

    let mut daemon =
        Daemon::start_isolated(DaemonOpts::direct("t23-chunk-rpc")).expect("start daemon");
    let rpc_out = sandbox.path("chunk-rpc-out");
    let mut client = daemon.client().expect("daemon client");
    let body = client
        .err(
            "P-BB-23-2",
            "render.sequence",
            json!({
                "out_dir": path_str(&rpc_out),
                "frames": [0, 1],
                "chunk_size": 2
            }),
            ErrorCode::ValidationError,
        )
        .expect("daemon RPC must reject chunk_size as VALIDATION_ERROR");
    assert!(
        body.message.contains("chunk_size"),
        "P-BB-23-2: RPC chunk_size rejection must name the knob: {body:?}"
    );
    assert!(
        dir_entries(&rpc_out).is_empty(),
        "P-BB-23-2: rejected RPC chunk_size wrote output files"
    );
    daemon.finish().expect("M-ALL-3: daemon must stop cleanly");
}

/// P-BB-23-2: invalid render.sequence parameters fail with VALIDATION_ERROR
/// (exit 2), a non-empty fix hint, and zero output files for every rejected shape.
#[test]
fn p_bb_23_2_sequence_validation_contracts() {
    require_blood("P-BB-23-2");
    let sandbox = Sandbox::new("t23-invalid-params").expect("sandbox");
    sandbox
        .run_blood("film", SCENE_SCRIPT, &["--no-qa"])
        .expect("build scene")
        .assert_ok("P-BB-23-2");
    let mut case = 0u32;
    bb_property(
        "P-BB-23-2",
        24,
        gens::tuple((gens::u8_range(0..=5), gens::u8_range(2..=9), gens::bool())),
        |_cx, (kind, value, extra)| {
            let dir = sandbox.path(format!("bad-{case}"));
            case += 1;
            let dir_s = path_str(&dir);
            let mut params = json!({
                "out_dir": dir_s,
                "engine": "CYCLES",
                "device": "CPU"
            });
            let expected = match kind {
                0 => {
                    params["frame_start"] = json!(i64::from(value) + 1);
                    params["frame_end"] = json!(i64::from(value));
                    "frame"
                }
                1 => {
                    params["frames"] = json!([0, 1]);
                    params["samples"] = json!(0);
                    "samples"
                }
                2 => {
                    params["frames"] = json!([]);
                    "frames"
                }
                3 => {
                    params["frames"] = json!([0]);
                    params["width"] = json!(1);
                    "width"
                }
                4 => {
                    params["frames"] = json!([0]);
                    params["height"] = json!(1);
                    "height"
                }
                _ => {
                    params["frame_start"] = json!(0);
                    params["frame_end"] = json!(1);
                    params["frame_step"] = json!(0);
                    "frame_step"
                }
            };
            if extra {
                params["detail"] = json!(true);
            }
            let out = sandbox
                .ba_json("film", "render.sequence", &params)
                .expect("run invalid render.sequence");
            let envelope = err_envelope(&out, "P-BB-23-2", "VALIDATION_ERROR", 2);
            assert!(
                envelope.to_string().contains(expected),
                "P-BB-23-2: rejection must name {expected}: {envelope}"
            );
            assert!(
                dir_entries(&dir).is_empty(),
                "P-BB-23-2: invalid parameters wrote output files: {:?}",
                dir_entries(&dir)
            );
        },
    )
    .check();
}

/// P-BB-23-1: sparse/duplicate/unsorted frame requests are normalized to a
/// sorted unique set; every expected frame file is written exactly once and decodes.
#[test]
fn p_bb_23_1_sequence_frame_selection_normalization() {
    let Some(_) = require_cycles("P-BB-23-1") else {
        return;
    };
    require_blood("P-BB-23-1");
    let sandbox = Sandbox::new("t23-frame-select").expect("sandbox");
    sandbox
        .run_blood("film", SCENE_SCRIPT, &["--no-qa"])
        .expect("build scene")
        .assert_ok("P-BB-23-1");
    let mut case = 0u32;
    bb_property(
        "P-BB-23-1",
        12,
        gens::vec(gens::i32_range(0..=14), 1..=3),
        |_cx, frames| {
            let expected: Vec<i32> = frames
                .iter()
                .copied()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            let out_dir = sandbox.path(format!("seq-{case}"));
            case += 1;
            let out = sandbox
                .ba_json(
                    "film",
                    "render.sequence",
                    &json!({
                        "out_dir": path_str(&out_dir),
                        "frames": frames,
                        "width": 16u32,
                        "height": 16u32,
                        "samples": 1u32,
                        "engine": "CYCLES",
                        "device": "CPU",
                        "detail": true
                    }),
                )
                .expect("run render.sequence");
            let result = ok_json(&out, "P-BB-23-1");
            assert_eq!(
                result["frames_rendered"].as_u64(),
                Some(expected.len() as u64),
                "P-BB-23-1: frames_rendered for {frames:?}: {result}"
            );
            assert_eq!(
                result["frame_count"].as_u64(),
                Some(expected.len() as u64),
                "P-BB-23-1: frame_count for {frames:?}: {result}"
            );
            let rows = result["frames"]
                .as_array()
                .expect("detail frames rows must be present");
            assert_eq!(rows.len(), expected.len(), "P-BB-23-1: rows for {frames:?}");
            for (row, frame) in rows.iter().zip(&expected) {
                assert_eq!(
                    row["frame"].as_i64(),
                    Some(i64::from(*frame)),
                    "P-BB-23-1: row order for {frames:?}: {rows:?}"
                );
            }
            assert_files(&out_dir, &frame_names(&expected, "png"), "P-BB-23-1");
            for frame in &expected {
                let path = out_dir.join(format!("frame_{frame:04}.png"));
                check_png(&path, 16, 16, "P-BB-23-1");
            }
        },
    )
    .check();
}

/// P-BB-23-2: adaptive sequence chunk_size follows the documented frame-count
/// buckets (1/4/10/16) and writes every selected frame.
#[test]
fn p_bb_23_2_adaptive_chunk_buckets() {
    let Some(_) = require_cycles("P-BB-23-2") else {
        return;
    };
    require_blood("P-BB-23-2");
    let sandbox = Sandbox::new("t23-chunk-buckets").expect("sandbox");
    sandbox
        .run_blood("film", SCENE_SCRIPT, &["--no-qa"])
        .expect("build scene")
        .assert_ok("P-BB-23-2");
    let mut case = 0u32;
    bb_property(
        "P-BB-23-2",
        5,
        gens::one_of(vec![
            gens::constant(1u32),
            gens::constant(2u32),
            gens::constant(8u32),
            gens::constant(9u32),
            gens::constant(32u32),
            gens::constant(33u32),
        ]),
        |_cx, count| {
            let expected_chunk = match count {
                0 | 1 => 1u64,
                2..=8 => 4,
                9..=32 => 10,
                _ => 16,
            };
            let frames: Vec<i32> = (0..i32::try_from(count).expect("frame count")).collect();
            let out_dir = sandbox.path(format!("chunk-{count}-{case}"));
            case += 1;
            let out = sandbox
                .ba_json(
                    "film",
                    "render.sequence",
                    &json!({
                        "out_dir": path_str(&out_dir),
                        "frames": frames,
                        "width": 8u32,
                        "height": 8u32,
                        "samples": 1u32,
                        "engine": "CYCLES",
                        "device": "CPU",
                        "detail": true
                    }),
                )
                .expect("run render.sequence");
            let result = ok_json(&out, "P-BB-23-2");
            assert_eq!(
                result["chunk_size"].as_u64(),
                Some(expected_chunk),
                "P-BB-23-2: chunk_size for {count} frames: {result}"
            );
            assert_eq!(
                result["frames_rendered"].as_u64(),
                Some(u64::from(count)),
                "P-BB-23-2: frames_rendered for {count} frames: {result}"
            );
            let chunks = result["chunks"]
                .as_array()
                .expect("chunks timing array");
            assert!(!chunks.is_empty(), "P-BB-23-2: empty chunks for {count}");
            for chunk in chunks {
                let start = chunk["frame_start"].as_i64().expect("chunk frame_start");
                let end = chunk["frame_end"].as_i64().expect("chunk frame_end");
                assert!(
                    start <= end && start >= 0 && end < i64::from(count),
                    "P-BB-23-2: invalid chunk range {start}..={end} for {count} frames"
                );
            }
            assert_files(&out_dir, &frame_names(&frames, "png"), "P-BB-23-2");
        },
    )
    .check();
}

/// P-BB-23-1: a distributed render.sequence across Home and two real paired
/// workers completes every frame, fans frames to remote lanes (home_frames < N),
/// reports the complete farm job, and matches a local single-node render.
#[test]
fn p_bb_23_1_distributed_sequence_parity() {
    let Some(_) = require_cycles("P-BB-23-1") else {
        return;
    };
    require_blood("P-BB-23-1");
    let cluster = cluster_and_scene_with("t23-dist", 2, None, "film", "P-BB-23-1");
    let frames: Vec<i32> = (0..8).collect();
    let out_dir = cluster.home.sb.path("dist-out");
    let out = cluster
        .home
        .sb
        .ba_json(
            "film",
            "render.sequence",
            &json!({
                "out_dir": path_str(&out_dir),
                "frames": frames,
                "width": 128u32,
                "height": 128u32,
                "samples": 2u32,
                "engine": "CYCLES",
                "device": "CPU",
                "detail": true
            }),
        )
        .expect("run distributed render.sequence");
    let result = ok_json(&out, "P-BB-23-1");
    assert_eq!(
        result["frames_rendered"].as_u64(),
        Some(8),
        "P-BB-23-1: {result}"
    );
    assert_eq!(result["frame_count"].as_u64(), Some(8), "P-BB-23-1: {result}");
    assert_eq!(result["engine"].as_str(), Some("CYCLES"), "P-BB-23-1: {result}");
    assert_eq!(result["device"].as_str(), Some("CPU"), "P-BB-23-1: {result}");
    assert_eq!(
        result["samples"].as_u64(),
        Some(2),
        "P-BB-23-1: {result}"
    );
    assert_eq!(
        result["resolution"],
        json!([128, 128, 100]),
        "P-BB-23-1: {result}"
    );
    let detail_chunks = result["chunks"]
        .as_array()
        .expect("P-BB-23-1: detail chunks timing array");
    assert!(!detail_chunks.is_empty(), "P-BB-23-1: {result}");
    let rows = result["frames"].as_array().expect("detail frame rows");
    assert_eq!(rows.len(), 8, "P-BB-23-1: detail rows {result}");
    for (row, frame) in rows.iter().zip(&frames) {
        assert_eq!(row["frame"].as_i64(), Some(i64::from(*frame)), "P-BB-23-1: {row}");
    }
    assert_files(&out_dir, &frame_names(&frames, "png"), "P-BB-23-1");
    let job = wait_distributed_job(&cluster, "film", 8, "P-BB-23-1");
    assert_eq!(job["stage"].as_str(), Some("complete"), "P-BB-23-1: {job}");
    assert_eq!(job["verified"].as_u64(), Some(8), "P-BB-23-1: {job}");

    let oracle_dir = tempfile::tempdir().expect("local oracle dir");
    let local = Sandbox::new("t23-local-parity").expect("local sandbox");
    local
        .run_blood("local", SCENE_SCRIPT, &["--no-qa"])
        .expect("local scene")
        .assert_ok("P-BB-23-1");
    let oracle_out = local
        .ba_json(
            "local",
            "render.sequence",
            &json!({
                "out_dir": path_str(oracle_dir.path()),
                "frames": frames,
                "width": 128u32,
                "height": 128u32,
                "samples": 2u32,
                "engine": "CYCLES",
                "device": "CPU"
            }),
        )
        .expect("local render.sequence");
    let oracle_result = ok_json(&oracle_out, "P-BB-23-1");
    assert_eq!(
        oracle_result["frames_rendered"].as_u64(),
        Some(8),
        "P-BB-23-1: local oracle result {oracle_result}"
    );

    let mut hashes = BTreeSet::new();
    for frame in &frames {
        let distributed_path = out_dir.join(format!("frame_{frame:04}.png"));
        let local_path = oracle_dir.path().join(format!("frame_{frame:04}.png"));
        let distributed = check_png(&distributed_path, 128, 128, "P-BB-23-1");
        let oracle = check_png(&local_path, 128, 128, "P-BB-23-1");
        let diff = image_diff(&distributed, &oracle).expect("image_diff");
        assert!(
            diff.mae <= 1.0,
            "P-BB-23-1: frame {frame} differs from local single-node render (mae={}, max_err={}, changed_frac={})",
            diff.mae,
            diff.max_err,
            diff.changed_frac
        );
        assert!(
            diff.max_err <= 32,
            "P-BB-23-1: frame {frame} max pixel error {} > 32",
            diff.max_err
        );
        assert!(
            diff.changed_frac <= 0.05,
            "P-BB-23-1: frame {frame} changed_frac {} > 0.05",
            diff.changed_frac
        );
        let hash = file_sha256(&distributed_path).expect("hash distributed frame");
        assert_eq!(hash.len(), 64, "P-BB-23-1: bad sha256 length");
        hashes.insert(hash);
    }
    assert_eq!(hashes.len(), frames.len(), "P-BB-23-1: animated frames must be distinct");
    let first = read_image(&oracle_dir.path().join("frame_0000.png")).expect("frame 0");
    let last = read_image(&oracle_dir.path().join("frame_0007.png")).expect("frame 7");
    let animated = image_diff(&first, &last).expect("animation diff");
    assert!(
        animated.changed_frac > 0.01,
        "P-BB-23-1: scene animation did not change pixels (changed_frac={})",
        animated.changed_frac
    );
}

/// P-BB-23-1 / P-BB-23-7: distributed contact sheet across both paired workers,
/// render.frame dispatch with --worker and --farm in PNG and OPEN_EXR, home/local
/// pinning, unknown-worker refusal, and case-insensitive ID-prefix selection.
#[test]
fn p_bb_23_1_frame_sheet_distribution_and_selector_pbt() {
    let Some(_) = require_cycles("P-BB-23-1") else {
        return;
    };
    require_blood("P-BB-23-1");
    let cluster = cluster_and_scene_with("t23-dispatch", 2, None, "film", "P-BB-23-1");
    let wid0 = cluster.worker_ids[0].clone();

    // 1. Contact sheet across Home + two workers.
    let sheet_path = cluster.home.sb.path("sheet.png");
    let sheet_out = cluster
        .home
        .sb
        .ba_json(
            "film",
            "render.contact_sheet",
            &json!({
                "path": path_str(&sheet_path),
                "frames": [0, 1, 2, 3],
                "tile_width": 128u32,
                "tile_height": 128u32,
                "samples": 1u32,
                "preset": "scene",
                "cols": 2u32,
                "gutter": 0u32,
                "label_position": "none",
                "device": "CPU"
            }),
        )
        .expect("render distributed contact_sheet");
    let sheet = ok_json(&sheet_out, "P-BB-23-1");
    assert_eq!(sheet["cols"].as_u64(), Some(2), "P-BB-23-1: {sheet}");
    assert_eq!(sheet["rows"].as_u64(), Some(2), "P-BB-23-1: {sheet}");
    assert_eq!(
        sheet["frames"].as_array().map(Vec::len),
        Some(4),
        "P-BB-23-1: sheet frames {sheet}"
    );
    let sheet_width = u32::try_from(sheet["width"].as_u64().expect("sheet width")).expect("width");
    let sheet_height =
        u32::try_from(sheet["height"].as_u64().expect("sheet height")).expect("height");
    assert!(
        sheet_width >= 256 && sheet_height >= 256,
        "P-BB-23-1: sheet {sheet_width}x{sheet_height} too small for 2x2 128px tiles"
    );
    let sheet_stats = check_png(&sheet_path, sheet_width, sheet_height, "P-BB-23-1");
    assert!(
        sheet_stats.distinct_colors > 8,
        "P-BB-23-1: contact sheet is visually flat (distinct_colors={})",
        sheet_stats.distinct_colors
    );
    let cells_path = PathBuf::from(sheet["cells"].as_str().expect("cells sidecar path"));
    let cells_doc: Value = serde_json::from_str(
        &fs::read_to_string(&cells_path).expect("read cells.json sidecar"),
    )
    .expect("parse cells.json sidecar");
    let cells = cells_doc["cells"].as_array().expect("cells array");
    assert_eq!(cells.len(), 4, "P-BB-23-1: cells {cells_doc}");
    let mut rects = Vec::new();
    for (index, cell) in cells.iter().enumerate() {
        assert_eq!(cell["index"].as_u64(), Some(index as u64), "P-BB-23-1: {cell}");
        assert_eq!(cell["frame"].as_i64(), Some(index as i64), "P-BB-23-1: {cell}");
        assert_eq!(
            cell["row"].as_u64(),
            Some((index / 2) as u64),
            "P-BB-23-1: {cell}"
        );
        assert_eq!(
            cell["col"].as_u64(),
            Some((index % 2) as u64),
            "P-BB-23-1: {cell}"
        );
        let rect = cell["rect"].as_array().expect("cell rect");
        assert_eq!(rect.len(), 4, "P-BB-23-1: rect {rect:?}");
        let values: Vec<u32> = rect
            .iter()
            .map(|value| u32::try_from(value.as_u64().expect("rect int")).expect("rect u32"))
            .collect();
        assert_eq!(
            (values[2], values[3]),
            (128, 128),
            "P-BB-23-1: cell tile geometry {values:?}"
        );
        assert!(
            values[0] + values[2] <= sheet_width && values[1] + values[3] <= sheet_height,
            "P-BB-23-1: cell rect {values:?} outside {sheet_width}x{sheet_height}"
        );
        rects.push([values[0], values[1], values[2], values[3]]);
    }
    let first_rect = rects[0];
    let last_rect = rects[3];
    let mut diff_sum = 0.0f64;
    let mut samples = 0u32;
    let step = 8u32;
    let mut y = first_rect[1] + 2;
    while y + 2 < first_rect[1] + first_rect[3] {
        let mut x = first_rect[0] + 2;
        while x + 2 < first_rect[0] + first_rect[2] {
            let a = sheet_stats.pixel(x, y);
            let b = sheet_stats.pixel(
                last_rect[0] + (x - first_rect[0]),
                last_rect[1] + (y - first_rect[1]),
            );
            for (a_channel, b_channel) in a.iter().zip(&b).take(3) {
                diff_sum += (f64::from(*a_channel) - f64::from(*b_channel)).abs();
            }
            samples += 1;
            x += step;
        }
        y += step;
    }
    let mean_pixel_diff = diff_sum / f64::from(3 * samples.max(1));
    assert!(
        mean_pixel_diff > 1.0,
        "P-BB-23-1: contact sheet frame 0 and frame 3 tiles look identical (mean diff {mean_pixel_diff})"
    );
    let sheet_job = wait_distributed_job(&cluster, "film", 4, "P-BB-23-1");
    assert_eq!(sheet_job["verified"].as_u64(), Some(4), "P-BB-23-1: {sheet_job}");
    cluster
        .home
        .wait_status(
            Duration::from_secs(15),
            "paired workers idle after sheet",
            |status| {
                cluster.worker_ids.iter().all(|wid| {
                    farm_worker(status, wid).is_some_and(|worker| {
                        worker["state"] == json!("idle")
                            && worker["leased"].as_array().is_some_and(Vec::is_empty)
                    })
                })
            },
        )
        .unwrap_or_else(|error| {
            panic!(
                "P-BB-23-1: workers did not return idle after sheet: {error:#}\n{}",
                cluster.home.dump_logs()
            )
        });

    // 2. render.frame pinned to a specific worker: PNG.
    let pinned_png = cluster.home.sb.path("pinned-worker.png");
    let pinned_out = cluster
        .home
        .sb
        .ba_json(
            "film",
            "render.frame",
            &json!({
                "path": path_str(&pinned_png),
                "frame": 2,
                "width": 64u32,
                "height": 48u32,
                "samples": 1u32,
                "engine": "CYCLES",
                "device": "CPU",
                "worker": wid0,
                "attach": "none"
            }),
        )
        .expect("render.frame --worker <id> PNG");
    let pinned = ok_json(&pinned_out, "P-BB-23-1");
    assert_eq!(pinned["frame"].as_i64(), Some(2), "P-BB-23-1: {pinned}");
    assert_eq!(pinned["width"].as_u64(), Some(64), "P-BB-23-1: {pinned}");
    assert_eq!(pinned["height"].as_u64(), Some(48), "P-BB-23-1: {pinned}");
    assert_eq!(pinned["engine"].as_str(), Some("CYCLES"), "P-BB-23-1: {pinned}");
    assert_eq!(pinned["device"].as_str(), Some("CPU"), "P-BB-23-1: {pinned}");
    check_png(&pinned_png, 64, 48, "P-BB-23-1");
    let pinned_job = wait_pinned_frame_job(&cluster, "film", &wid0, "P-BB-23-1");
    assert_eq!(pinned_job["verified"].as_u64(), Some(1), "P-BB-23-1: {pinned_job}");

    // 3. --farm auto-selection in PNG.
    let farm_png = cluster.home.sb.path("farm-auto.png");
    let is_remote_frame_job = |job: &Value| {
        job["session"] == json!("film")
            && job["total"] == json!(1)
            && job["stage"] == json!("complete")
            && job["verified"] == json!(1)
            && job["home_frames"] == json!(0)
            && job["lanes"].as_array().is_some_and(|lanes| {
                lanes.iter().any(|lane| {
                    lane["verified"] == json!(1)
                        && cluster
                            .worker_ids
                            .iter()
                            .any(|id| lane["id"] == json!(id))
                })
            })
    };
    let remote_jobs_before = farm_job_count(&cluster.home, &is_remote_frame_job);
    let farm_out = cluster
        .home
        .sb
        .ba_json(
            "film",
            "render.frame",
            &json!({
                "path": path_str(&farm_png),
                "frame": 3,
                "width": 128u32,
                "height": 128u32,
                "samples": 1u32,
                "engine": "CYCLES",
                "device": "CPU",
                "farm": true,
                "attach": "none"
            }),
        )
        .expect("render.frame --farm PNG");
    let farm_res = ok_json(&farm_out, "P-BB-23-1");
    assert_eq!(farm_res["width"].as_u64(), Some(128), "P-BB-23-1: {farm_res}");
    check_png(&farm_png, 128, 128, "P-BB-23-1");
    wait_until_some(
        Duration::from_secs(20),
        Duration::from_millis(40),
        "new remote farm.frame job complete",
        || {
            let count = farm_job_count(&cluster.home, &is_remote_frame_job);
            (count > remote_jobs_before).then_some(())
        },
    )
    .unwrap_or_else(|error| {
        panic!(
            "P-BB-23-1: --farm PNG did not record a new remote frame job: {error:#}\n{}",
            cluster.home.dump_logs()
        )
    });

    // 4. --worker home / local stay on the submitting machine.
    for selector in ["home", "local"] {
        let local_path = cluster.home.sb.path(format!("local-{selector}.png"));
        let out = cluster
            .home
            .sb
            .ba_json(
                "film",
                "render.frame",
                &json!({
                    "path": path_str(&local_path),
                    "frame": 1,
                    "width": 64u32,
                    "height": 48u32,
                    "samples": 1u32,
                    "engine": "CYCLES",
                    "device": "CPU",
                    "worker": selector,
                    "attach": "none"
                }),
            )
            .expect("render.frame --worker home/local");
        let result = ok_json(&out, "P-BB-23-1");
        assert_eq!(result["device"].as_str(), Some("CPU"), "P-BB-23-1: {result}");
        assert_eq!(result["width"].as_u64(), Some(64), "P-BB-23-1: {result}");
        check_png(&local_path, 64, 48, "P-BB-23-1");
    }

    // 5. Unknown worker selectors fail closed with available workers and no output.
    let bad_png = cluster.home.sb.path("unknown-worker.png");
    let selector = "deadbeefcafebabe";
    let bad_out = cluster
        .home
        .sb
        .ba_json(
            "film",
            "render.frame",
            &json!({
                "path": path_str(&bad_png),
                "frame": 1,
                "width": 64u32,
                "height": 48u32,
                "samples": 1u32,
                "engine": "CYCLES",
                "device": "CPU",
                "worker": selector,
                "attach": "none",
                "no_wait": true
            }),
        )
        .expect("render.frame unknown worker");
    let bad = err_envelope(&bad_out, "P-BB-23-1", "INVALID_STATE", 5);
    assert_eq!(
        bad.pointer("/error/details/reason").and_then(Value::as_str),
        Some("unknown_offline_or_unauthorized"),
        "P-BB-23-1: unknown worker reason: {bad}"
    );
    let available = bad
        .pointer("/error/details/available_workers")
        .and_then(Value::as_array)
        .expect("available_workers detail");
    assert!(available.iter().any(|value| value == "home"), "P-BB-23-1: {bad}");
    for id in &cluster.worker_ids {
        assert!(
            available.iter().any(|value| value == id),
            "P-BB-23-1: available_workers missing {id}: {bad}"
        );
    }
    assert!(
        !bad.to_string().contains(selector),
        "P-BB-23-1: unknown worker error must not echo selector: {bad}"
    );
    assert!(!bad_png.exists(), "P-BB-23-1: unknown worker wrote an image");

    let bad_sheet = cluster.home.sb.path("unknown-sheet.png");
    let bad_sheet_out = cluster
        .home
        .sb
        .ba_json(
            "film",
            "render.contact_sheet",
            &json!({
                "path": path_str(&bad_sheet),
                "frames": [0, 1],
                "tile_width": 128u32,
                "tile_height": 128u32,
                "samples": 1u32,
                "preset": "scene",
                "worker": selector
            }),
        )
        .expect("render.contact_sheet unknown worker");
    let bad_sheet_err = err_envelope(&bad_sheet_out, "P-BB-23-1", "INVALID_STATE", 5);
    assert_eq!(
        bad_sheet_err
            .pointer("/error/details/reason")
            .and_then(Value::as_str),
        Some("unknown_offline_or_unauthorized"),
        "P-BB-23-1: unknown sheet worker: {bad_sheet_err}"
    );
    assert!(!bad_sheet.exists(), "P-BB-23-1: unknown worker wrote a sheet");

    // 6. P-BB-23-7: any 8..=64 hex prefix (case-insensitive) selects the worker.
    let mut case = 0u32;
    bb_property(
        "P-BB-23-7",
        4,
        gens::tuple((gens::u32_range(8..=64), gens::bool())),
        |_cx, (len, uppercase)| {
            let whole = &cluster.worker_ids[0];
            let mut selected = whole[..usize::try_from(len).expect("prefix length")].to_owned();
            if uppercase {
                selected = selected.to_ascii_uppercase();
            }
            let path = cluster
                .home
                .sb
                .path(format!("selector-{len}-{uppercase}-{case}.png"));
            case += 1;
            let out = cluster
                .home
                .sb
                .ba_json(
                    "film",
                    "render.frame",
                    &json!({
                        "path": path_str(&path),
                        "frame": 0,
                        "width": 64u32,
                        "height": 48u32,
                        "samples": 1u32,
                        "engine": "CYCLES",
                        "device": "CPU",
                        "worker": selected,
                        "attach": "none"
                    }),
                )
                .expect("render.frame by worker ID prefix");
            let result = ok_json(&out, "P-BB-23-7");
            assert_eq!(result["width"].as_u64(), Some(64), "P-BB-23-7: {result}");
            check_png(&path, 64, 48, "P-BB-23-7");
        },
    )
    .check();
}

/// P-BB-23-1: Cycles farm renders of an `OPEN_EXR` on a paired worker and via
/// `--farm` succeed through the shared farm frame verification path. Both
/// produce an `OPEN_EXR` receipt whose sha256 matches the EXR on disk and whose
/// pixels decode with exact dimensions and finite channels.
#[test]
fn p_bb_23_1_remote_worker_open_exr() {
    let Some(_) = require_cycles("P-BB-23-1") else {
        return;
    };
    require_blood("P-BB-23-1");
    let cluster = cluster_and_scene_with("t23-dispatch-exr", 2, None, "film", "P-BB-23-1");
    let wid0 = cluster.worker_ids[0].clone();

    let pinned_exr = cluster.home.sb.path("pinned-worker.exr");
    let exr_out = cluster
        .home
        .sb
        .ba_json(
            "film",
            "render.frame",
            &json!({
                "path": path_str(&pinned_exr),
                "frame": 2,
                "width": 64u32,
                "height": 48u32,
                "samples": 1u32,
                "engine": "CYCLES",
                "device": "CPU",
                "file_format": "OPEN_EXR",
                "worker": wid0,
                "attach": "none"
            }),
        )
        .expect("render.frame --worker <id> OPEN_EXR");
    let exr = ok_json(&exr_out, "P-BB-23-1");
    assert_eq!(exr["file_format"].as_str(), Some("OPEN_EXR"), "P-BB-23-1: {exr}");
    assert_eq!(
        exr["sha256"].as_str(),
        Some(file_sha256(&pinned_exr).expect("hash exr").as_str()),
        "P-BB-23-1: EXR sha256 {exr}"
    );
    check_exr(&pinned_exr, 64, 48, "P-BB-23-1");

    let farm_exr = cluster.home.sb.path("farm-auto.exr");
    let farm_exr_out = cluster
        .home
        .sb
        .ba_json(
            "film",
            "render.frame",
            &json!({
                "path": path_str(&farm_exr),
                "frame": 3,
                "width": 128u32,
                "height": 128u32,
                "samples": 1u32,
                "engine": "CYCLES",
                "device": "CPU",
                "file_format": "OPEN_EXR",
                "farm": true,
                "attach": "none"
            }),
        )
        .expect("render.frame --farm OPEN_EXR");
    let farm_exr_res = ok_json(&farm_exr_out, "P-BB-23-1");
    assert_eq!(
        farm_exr_res["file_format"].as_str(),
        Some("OPEN_EXR"),
        "P-BB-23-1: {farm_exr_res}"
    );
    assert_eq!(
        farm_exr_res["sha256"].as_str(),
        Some(file_sha256(&farm_exr).expect("hash farm exr").as_str()),
        "P-BB-23-1: farm EXR sha256 {farm_exr_res}"
    );
    check_exr(&farm_exr, 128, 128, "P-BB-23-1");
}

/// P-BB-23-1: Cycles farm renders of `OPEN_EXR_MULTILAYER` on a pinned worker
/// and via `--farm` succeed for the default named layer and for an explicit
/// `depth` AOV pass, returning multipart EXRs with exact sha256/dimensions and
/// finite named-layer channels.
#[test]
fn p_bb_23_1_remote_worker_open_exr_multilayer() {
    let Some(_) = require_cycles("P-BB-23-1") else {
        return;
    };
    require_blood("P-BB-23-1");
    let cluster = cluster_and_scene_with(
        "t23-dispatch-exr-multilayer",
        2,
        None,
        "film",
        "P-BB-23-1",
    );
    let wid0 = cluster.worker_ids[0].clone();

    // (a) Pinned worker, default named ViewLayer.Combined layer, no explicit passes.
    let pinned_default = cluster.home.sb.path("pinned-multilayer-default.exr");
    let default_out = cluster
        .home
        .sb
        .ba_json(
            "film",
            "render.frame",
            &json!({
                "path": path_str(&pinned_default),
                "frame": 2,
                "width": 64u32,
                "height": 48u32,
                "samples": 1u32,
                "engine": "CYCLES",
                "device": "CPU",
                "file_format": "OPEN_EXR_MULTILAYER",
                "worker": wid0.clone(),
                "attach": "none"
            }),
        )
        .expect("render.frame --worker <id> OPEN_EXR_MULTILAYER");
    let default_res = ok_json(&default_out, "P-BB-23-1");
    assert_eq!(
        default_res["file_format"].as_str(),
        Some("OPEN_EXR_MULTILAYER"),
        "P-BB-23-1: {default_res}"
    );
    assert_eq!(
        default_res["sha256"].as_str(),
        Some(file_sha256(&pinned_default).expect("hash multilayer exr").as_str()),
        "P-BB-23-1: multilayer sha256 {default_res}"
    );
    check_multilayer_exr(&pinned_default, 64, 48, 1, "P-BB-23-1");

    // (b) Pinned worker with explicit depth pass -> Combined + Depth multipart layers.
    let pinned_depth = cluster.home.sb.path("pinned-multilayer-depth.exr");
    let depth_out = cluster
        .home
        .sb
        .ba_json(
            "film",
            "render.frame",
            &json!({
                "path": path_str(&pinned_depth),
                "frame": 3,
                "width": 64u32,
                "height": 48u32,
                "samples": 1u32,
                "engine": "CYCLES",
                "device": "CPU",
                "file_format": "OPEN_EXR_MULTILAYER",
                "passes": ["depth"],
                "worker": wid0,
                "attach": "none"
            }),
        )
        .expect("render.frame --worker <id> OPEN_EXR_MULTILAYER depth");
    let depth_res = ok_json(&depth_out, "P-BB-23-1");
    assert_eq!(
        depth_res["file_format"].as_str(),
        Some("OPEN_EXR_MULTILAYER"),
        "P-BB-23-1: {depth_res}"
    );
    assert_eq!(
        depth_res["sha256"].as_str(),
        Some(file_sha256(&pinned_depth).expect("hash depth multilayer exr").as_str()),
        "P-BB-23-1: depth multilayer sha256 {depth_res}"
    );
    check_multilayer_exr(&pinned_depth, 64, 48, 2, "P-BB-23-1");

    // (c) Auto-scheduled farm render with explicit depth pass.
    let farm_depth = cluster.home.sb.path("farm-multilayer-depth.exr");
    let farm_depth_out = cluster
        .home
        .sb
        .ba_json(
            "film",
            "render.frame",
            &json!({
                "path": path_str(&farm_depth),
                "frame": 4,
                "width": 128u32,
                "height": 128u32,
                "samples": 1u32,
                "engine": "CYCLES",
                "device": "CPU",
                "file_format": "OPEN_EXR_MULTILAYER",
                "passes": ["depth"],
                "farm": true,
                "attach": "none"
            }),
        )
        .expect("render.frame --farm OPEN_EXR_MULTILAYER depth");
    let farm_depth_res = ok_json(&farm_depth_out, "P-BB-23-1");
    assert_eq!(
        farm_depth_res["file_format"].as_str(),
        Some("OPEN_EXR_MULTILAYER"),
        "P-BB-23-1: {farm_depth_res}"
    );
    assert_eq!(
        farm_depth_res["sha256"].as_str(),
        Some(file_sha256(&farm_depth).expect("hash farm depth multilayer exr").as_str()),
        "P-BB-23-1: farm depth multilayer sha256 {farm_depth_res}"
    );
    check_multilayer_exr(&farm_depth, 128, 128, 2, "P-BB-23-1");
}

/// P-BB-23-1: `ba-daemon --farm-verify` accepts valid single-layer and
/// multipart OpenEXR frames and rejects empty, malformed, wrong-dimension,
/// cropped-dataWindow and truncated frames with a non-zero exit and no stdout.
#[test]
fn p_bb_23_1_farm_verify_exr_and_corrupt_rejection() {
    let sb = Sandbox::new("t23-farm-verify-exr").expect("sandbox");
    let single = exr_test_bytes([8, 6], vec![exr_test_layer(None, [0, 0], [8, 6])]);
    let multilayer = exr_test_bytes(
        [8, 6],
        vec![
            exr_test_layer(Some("ViewLayer.Combined"), [0, 0], [8, 6]),
            exr_test_layer(Some("ViewLayer.Depth"), [0, 0], [8, 6]),
        ],
    );
    let cropped = exr_test_bytes([8, 6], vec![exr_test_layer(None, [0, 0], [4, 4])]);

    for (label, payload) in [("single-layer", &single), ("multipart", &multilayer)] {
        let out = farm_verify(&sb, [8, 6], payload);
        assert!(
            out.success(),
            "P-BB-23-1: --farm-verify must accept {label} EXR\n{}",
            out.summary()
        );
        assert_eq!(
            out.code,
            Some(0),
            "P-BB-23-1: --farm-verify must exit zero for {label} EXR\n{}",
            out.summary()
        );
        assert_eq!(
            out.stdout_bytes.as_slice(),
            payload.as_slice(),
            "P-BB-23-1: --farm-verify must return exact {label} EXR bytes"
        );
        assert!(
            !out.stderr.contains("panicked at"),
            "P-BB-23-1: --farm-verify panicked on {label} EXR\n{}",
            out.summary()
        );
    }

    assert_farm_verify_rejected(&sb, "empty payload", [8, 6], &[]);
    let mut bad_magic = single.clone();
    bad_magic[0] ^= 0xff;
    assert_farm_verify_rejected(&sb, "bad magic", [8, 6], &bad_magic);
    let mut bad_version_1 = single.clone();
    bad_version_1[4] = 1;
    assert_farm_verify_rejected(&sb, "bad version 1", [8, 6], &bad_version_1);
    let mut bad_version_3 = single.clone();
    bad_version_3[4] = 3;
    assert_farm_verify_rejected(&sb, "bad version 3", [8, 6], &bad_version_3);
    for len in [4usize, 8, 20] {
        assert_farm_verify_rejected(
            &sb,
            &format!("truncated header {len}"),
            [8, 6],
            &single[..len],
        );
    }
    assert_farm_verify_rejected(&sb, "wrong width", [8, 7], &single);
    assert_farm_verify_rejected(&sb, "wrong height", [6, 8], &single);
    assert_farm_verify_rejected(&sb, "cropped dataWindow", [8, 6], &cropped);
    assert_farm_verify_rejected(
        &sb,
        "truncated pixel payload",
        [8, 6],
        &single[..single.len() / 2],
    );

    let max_len = single.len() - 1;
    bb_property(
        "P-BB-23-1-exr-corrupt",
        16,
        gens::tuple((gens::u8_range(0..=3), gens::usize_range(0..=max_len))),
        |_cx, (kind, len)| {
            let mut payload = single[..len].to_vec();
            match kind {
                1 if !payload.is_empty() => payload[0] ^= 0xff,
                2 if payload.len() > 4 => payload[4] = 1,
                3 if payload.len() > 4 => payload[4] = 3,
                _ => {}
            }
            let label = format!("pbt kind={kind} len={len}");
            assert_farm_verify_rejected(&sb, &label, [8, 6], &payload);
        },
    )
    .check();
}

/// P-BB-23-6: holding the shared farm foreground lock yields the co-located
/// worker with local_priority; pinned --no-wait refuses with zero output, a
/// default pinned request waits without publishing, and releasing restores the
/// CPU lane. Repeated hold/release cycles never demote the backend.
#[test]
fn p_bb_23_6_foreground_yield_and_waiting_recovery() {
    let Some(_) = require_cycles("P-BB-23-6") else {
        return;
    };
    require_blood("P-BB-23-6");
    let cluster = cluster_and_scene_with("t23-yield", 1, None, "film", "P-BB-23-6");
    let wid = cluster.worker_ids[0].clone();
    let foreground_path = cluster.workers[0]
        .sb
        .runtime_dir
        .join("farm/foreground");

    let lock = cluster.workers[0]
        .hold_foreground_lock()
        .expect("hold worker foreground lock");
    assert!(
        is_flock_held(&foreground_path),
        "P-BB-23-6: foreground flock must be held"
    );
    cluster
        .home
        .wait_status(
            Duration::from_secs(15),
            "worker yielded with local_priority",
            |status| {
                farm_worker(status, &wid).is_some_and(|worker| {
                    worker["state"] == json!("yielded")
                        && worker["reason"] == json!("local_priority")
                        && worker["cycles"] == json!("CPU")
                })
            },
        )
        .unwrap_or_else(|error| {
            panic!(
                "P-BB-23-6: worker did not yield: {error:#}\n{}",
                cluster.home.dump_logs()
            )
        });

    let no_wait_dir = cluster.home.sb.path("yield-no-wait");
    let no_wait_out = cluster
        .home
        .sb
        .ba_json(
            "film",
            "render.sequence",
            &json!({
                "out_dir": path_str(&no_wait_dir),
                "frames": [0, 1],
                "width": 64u32,
                "height": 48u32,
                "samples": 1u32,
                "engine": "CYCLES",
                "device": "CPU",
                "worker": wid,
                "no_wait": true
            }),
        )
        .expect("pinned --no-wait while yielded");
    let no_wait_err = err_envelope(&no_wait_out, "P-BB-23-6", "INVALID_STATE", 5);
    let reason = no_wait_err
        .pointer("/error/details/reason")
        .and_then(Value::as_str)
        .unwrap_or("");
    assert!(
        matches!(reason, "worker_busy" | "local_priority"),
        "P-BB-23-6: expected worker_busy/local_priority, got {no_wait_err}"
    );
    assert!(
        dir_entries(&no_wait_dir).is_empty(),
        "P-BB-23-6: yielded --no-wait wrote files"
    );

    let wait_dir = cluster.home.sb.path("yield-wait");
    let submitted = cluster
        .home
        .sb
        .ba_json(
            "film",
            "render.sequence",
            &json!({
                "out_dir": path_str(&wait_dir),
                "frames": [0, 1],
                "width": 64u32,
                "height": 48u32,
                "samples": 1u32,
                "engine": "CYCLES",
                "device": "CPU",
                "worker": wid,
                "background": true,
                "job_name": "yield-wait"
            }),
        )
        .expect("submit pinned waiting sequence");
    let job_id = ok_json(&submitted, "P-BB-23-6")["job_id"]
        .as_str()
        .expect("background job_id")
        .to_owned();
    cluster
        .home
        .wait_status(
            Duration::from_secs(15),
            "pinned waiter queued behind local_priority",
            |status| {
                farm_worker(status, &wid).is_some_and(|worker| {
                    worker["waiting"].as_u64().unwrap_or(0) >= 1
                        && worker["queue"].as_array().is_some_and(|queue| {
                            queue
                                .iter()
                                .any(|row| row["session"] == json!("film"))
                        })
                })
            },
        )
        .unwrap_or_else(|error| {
            panic!(
                "P-BB-23-6: waiter did not queue: {error:#}\n{}",
                cluster.home.dump_logs()
            )
        });
    assert!(
        dir_entries(&wait_dir).is_empty(),
        "P-BB-23-6: queued render published while worker was yielded"
    );
    let waiting_state = ok_json(
        &cluster
            .home
            .sb
            .ba_json("film", "job.status", &json!({"job_id": job_id}))
            .expect("job.status"),
        "P-BB-23-6",
    );
    assert_eq!(
        waiting_state["state"].as_str(),
        Some("running"),
        "P-BB-23-6: queued job state {waiting_state}"
    );

    drop(lock);
    assert!(
        !is_flock_held(&foreground_path),
        "P-BB-23-6: foreground flock must release when dropped"
    );
    cluster
        .home
        .wait_status(
            Duration::from_secs(15),
            "worker idle after foreground release",
            |status| {
                farm_worker(status, &wid).is_some_and(|worker| {
                    worker["state"] == json!("idle")
                        && worker["leased"]
                            .as_array()
                            .is_some_and(Vec::is_empty)
                        && worker["cycles"] == json!("CPU")
                })
            },
        )
        .unwrap_or_else(|error| {
            panic!(
                "P-BB-23-6: worker did not recover after release: {error:#}\n{}",
                cluster.home.dump_logs()
            )
        });
    let waited = ok_json(
        &cluster
            .home
            .sb
            .ba_json(
                "film",
                "job.wait",
                &json!({"job_id": job_id, "timeout_ms": 30000}),
            )
            .expect("job.wait"),
        "P-BB-23-6",
    );
    assert_eq!(
        waited["state"].as_str(),
        Some("succeeded"),
        "P-BB-23-6: waited job did not succeed: {waited}"
    );
    assert_eq!(
        waited["result"]["frames_rendered"].as_u64(),
        Some(2),
        "P-BB-23-6: waited result {waited}"
    );
    assert_files(&wait_dir, &frame_names(&[0, 1], "png"), "P-BB-23-6");
    for frame in [0, 1] {
        check_png(
            &wait_dir.join(format!("frame_{frame:04}.png")),
            64,
            48,
            "P-BB-23-6",
        );
    }
    let job = wait_farm_job(
        &cluster.home,
        Duration::from_secs(10),
        "waited pinned farm job",
        "P-BB-23-6",
        |job| {
            job["job"] == json!(job_id)
                && job["stage"] == json!("complete")
                && job["verified"] == json!(2)
                && job["home_frames"] == json!(0)
        },
    );
    assert_eq!(job["total"].as_u64(), Some(2), "P-BB-23-6: {job}");

    // P-BB-23-6 PBT: repeated hold/release rounds keep the CPU lane and recover.
    let mut case = 0u32;
    bb_property(
        "P-BB-23-6",
        2,
        gens::u8_range(1..=3),
        |_cx, rounds| {
            for _ in 0..rounds {
                let lock = cluster
                    .workers[0]
                    .hold_foreground_lock()
                    .expect("hold foreground lock");
                assert!(
                    is_flock_held(&foreground_path),
                    "P-BB-23-6: PBT lock must be held"
                );
                cluster
                    .home
                    .wait_status(
                        Duration::from_secs(15),
                        "PBT worker yielded",
                        |status| {
                            farm_worker(status, &wid).is_some_and(|worker| {
                                worker["state"] == json!("yielded")
                                    && worker["reason"] == json!("local_priority")
                                    && worker["cycles"] == json!("CPU")
                            })
                        },
                    )
                    .unwrap_or_else(|error| {
                        panic!(
                            "P-BB-23-6: PBT yield failed: {error:#}\n{}",
                            cluster.home.dump_logs()
                        )
                    });
                drop(lock);
                cluster
                    .home
                    .wait_status(
                        Duration::from_secs(15),
                        "PBT worker idle",
                        |status| {
                            farm_worker(status, &wid).is_some_and(|worker| {
                                worker["state"] == json!("idle")
                                    && worker["cycles"] == json!("CPU")
                            })
                        },
                    )
                    .unwrap_or_else(|error| {
                        panic!(
                            "P-BB-23-6: PBT release failed: {error:#}\n{}",
                            cluster.home.dump_logs()
                        )
                    });
            }
            let still = cluster.home.sb.path(format!("pbt-yield-{case}.png"));
            case += 1;
            let out = cluster
                .home
                .sb
                .ba_json(
                    "film",
                    "render.frame",
                    &json!({
                        "path": path_str(&still),
                        "frame": 0,
                        "width": 64u32,
                        "height": 48u32,
                        "samples": 1u32,
                        "engine": "CYCLES",
                        "device": "CPU",
                        "worker": wid,
                        "attach": "none",
                        "no_wait": true
                    }),
                )
                .expect("PBT pinned render.frame");
            let result = ok_json(&out, "P-BB-23-6");
            assert_eq!(result["width"].as_u64(), Some(64), "P-BB-23-6: {result}");
            check_png(&still, 64, 48, "P-BB-23-6");
        },
    )
    .check();
}

/// P-BB-23-4: SIGKILLing a worker broker mid-sequence preserves verified frames;
/// revoking the dead worker evicts its suspended lease so surviving lanes retry
/// and finish 100% valid, distinct PNGs.
#[test]
fn p_bb_23_4_worker_sigkill_reassignment_recovery() {
    let Some(real) = require_cycles("P-BB-23-4") else {
        return;
    };
    require_blood("P-BB-23-4");
    let (_wrapper, bins) = slow_cycles_bins(&real, 600, "kill");
    let cluster = cluster_and_scene_with("t23-kill", 2, Some(bins), "film", "P-BB-23-4");
    let wid0 = cluster.worker_ids[0].clone();
    let wid1 = cluster.worker_ids[1].clone();
    let frames: Vec<i32> = (0..10).collect();
    let out_dir = cluster.home.sb.path("kill-out");
    let submitted = cluster
        .home
        .sb
        .ba_json(
            "film",
            "render.sequence",
            &json!({
                "out_dir": path_str(&out_dir),
                "frames": frames,
                "width": 128u32,
                "height": 128u32,
                "samples": 2u32,
                "engine": "CYCLES",
                "device": "CPU",
                "background": true,
                "job_name": "kill-job"
            }),
        )
        .expect("submit background sequence");
    let job_id = ok_json(&submitted, "P-BB-23-4")["job_id"]
        .as_str()
        .expect("background job_id")
        .to_owned();
    wait_until_some(
        Duration::from_secs(20),
        Duration::from_millis(25),
        "worker0 leases a frame while job renders",
        || {
            let status = cluster.home.status().ok()?;
            let worker = farm_worker(&status, &wid0)?;
            let leased = worker["leased"]
                .as_array()
                .is_some_and(|frames| !frames.is_empty());
            let rendering = status
                .pointer("/farm/jobs")?
                .as_array()?
                .iter()
                .any(|job| job["job"] == json!(job_id) && job["stage"] == json!("render"));
            (leased && rendering).then_some(())
        },
    )
    .unwrap_or_else(|error| {
        panic!(
            "P-BB-23-4: worker0 never held a lease mid-sequence: {error:#}\n{}",
            cluster.home.dump_logs()
        )
    });

    let killed = cluster.workers[0].kill_broker(libc::SIGKILL);
    assert!(
        !killed.is_empty(),
        "P-BB-23-4: expected a live worker broker lock holder to SIGKILL"
    );
    cluster.workers[0].sb.stop_all();
    cluster
        .home
        .wait_status(
            Duration::from_secs(15),
            "worker0 reconnecting/offline after SIGKILL",
            |status| {
                farm_worker(status, &wid0).is_none_or(|worker| {
                    worker["state"] == json!("reconnecting") || worker["state"] == json!("offline")
                })
            },
        )
        .unwrap_or_else(|error| {
            panic!(
                "P-BB-23-4: home did not observe the dead worker: {error:#}\n{}",
                cluster.home.dump_logs()
            )
        });

    // Unclean disconnect keeps leases through a 60s grace; revocation evicts the
    // dead worker immediately so the surviving lanes retry them.
    let revoke = cluster
        .home
        .sb
        .ba(&["worker", "revoke", &wid0])
        .expect("revoke dead worker");
    revoke.assert_ok("P-BB-23-4");

    let job = wait_farm_job(
        &cluster.home,
        Duration::from_secs(50),
        "recovered sequence complete",
        "P-BB-23-4",
        |job| {
            job["job"] == json!(job_id)
                && job["stage"] == json!("complete")
                && job["verified"] == json!(10)
        },
    );
    assert_eq!(job["total"].as_u64(), Some(10), "P-BB-23-4: {job}");
    assert!(
        job["retries"].as_u64().unwrap_or(0) > 0,
        "P-BB-23-4: killed lease must be retried: {job}"
    );
    let served = ok_json(
        &cluster
            .home
            .sb
            .ba_json(
                "film",
                "job.wait",
                &json!({"job_id": job_id, "timeout_ms": 30000}),
            )
            .expect("job.wait"),
        "P-BB-23-4",
    );
    assert_eq!(
        served["state"].as_str(),
        Some("succeeded"),
        "P-BB-23-4: recovered job {served}"
    );
    assert_eq!(
        served["result"]["frames_rendered"].as_u64(),
        Some(10),
        "P-BB-23-4: recovered result {served}"
    );
    assert_files(&out_dir, &frame_names(&frames, "png"), "P-BB-23-4");
    let mut hashes = BTreeSet::new();
    for frame in &frames {
        let path = out_dir.join(format!("frame_{frame:04}.png"));
        check_png(&path, 128, 128, "P-BB-23-4");
        hashes.insert(file_sha256(&path).expect("hash recovered frame"));
    }
    assert_eq!(hashes.len(), frames.len(), "P-BB-23-4: recovered frames must be distinct");
    let final_status = cluster
        .home
        .wait_status(
            Duration::from_secs(15),
            "surviving worker idle after recovery",
            |status| {
                farm_worker(status, &wid1).is_some_and(|worker| {
                    worker["state"] == json!("idle")
                        && worker["leased"].as_array().is_some_and(Vec::is_empty)
                })
            },
        )
        .unwrap_or_else(|error| {
            panic!(
                "P-BB-23-4: surviving worker never returned idle: {error:#}\n{}",
                cluster.home.dump_logs()
            )
        });
    assert!(
        farm_worker(&final_status, &wid0).is_none(),
        "P-BB-23-4: revoked worker must not remain live: {final_status}"
    );
}

/// P-BB-23-5: cancelling a background distributed sequence stops cleanly with
/// no orphaned render child, preserves every verified PNG + BARS0001 sidecar,
/// and a resume skips committed frames, removes the sidecar, and finishes all.
#[test]
fn p_bb_23_5_cancellation_preserves_verified_and_resumes() {
    let Some(real) = require_cycles("P-BB-23-5") else {
        return;
    };
    require_blood("P-BB-23-5");
    let (_wrapper, bins) = slow_cycles_bins(&real, 500, "cancel");
    let cluster = cluster_and_scene_with("t23-cancel", 1, Some(bins), "film", "P-BB-23-5");
    let wid = cluster.worker_ids[0].clone();
    let frames: Vec<i32> = (0..12).collect();
    let out_dir = cluster.home.sb.path("cancel-out");
    let submitted = cluster
        .home
        .sb
        .ba_json(
            "film",
            "render.sequence",
            &json!({
                "out_dir": path_str(&out_dir),
                "frames": frames,
                "width": 128u32,
                "height": 128u32,
                "samples": 4u32,
                "engine": "CYCLES",
                "device": "CPU",
                "worker": wid,
                "background": true,
                "job_name": "cancel-job"
            }),
        )
        .expect("submit background sequence");
    let job_id = ok_json(&submitted, "P-BB-23-5")["job_id"]
        .as_str()
        .expect("background job_id")
        .to_owned();

    wait_until_some(
        Duration::from_secs(30),
        Duration::from_millis(25),
        "first verified farm frame published",
        || {
            for entry in fs::read_dir(&out_dir).ok()?.flatten() {
                let name = entry.file_name().to_string_lossy().into_owned();
                if name.starts_with("frame_")
                    && name.ends_with(".png")
                    && entry.metadata().ok()?.len() > 0
                {
                    return Some(());
                }
            }
            None
        },
    )
    .unwrap_or_else(|error| {
        panic!(
            "P-BB-23-5: no verified frame was published: {error:#}\n{}",
            cluster.home.dump_logs()
        )
    });

    let cancel_result = ok_json(
        &cluster
            .home
            .sb
            .ba_json("film", "job.cancel", &json!({"job_id": job_id}))
            .expect("job.cancel"),
        "P-BB-23-5",
    );
    assert_eq!(
        cancel_result["cancelled"].as_bool(),
        Some(true),
        "P-BB-23-5: cancel must be accepted while running: {cancel_result}"
    );
    let terminal = ok_json(
        &cluster
            .home
            .sb
            .ba_json(
                "film",
                "job.wait",
                &json!({"job_id": job_id, "timeout_ms": 30000}),
            )
            .expect("job.wait"),
        "P-BB-23-5",
    );
    assert_eq!(
        terminal["state"].as_str(),
        Some("cancelled"),
        "P-BB-23-5: cancelled job terminal state: {terminal}"
    );
    assert_eq!(
        terminal["error"]["code"].as_str(),
        Some("JOB_CANCELLED"),
        "P-BB-23-5: cancelled job error: {terminal}"
    );
    let farm_job = wait_farm_job(
        &cluster.home,
        Duration::from_secs(15),
        "farm job cancelled",
        "P-BB-23-5",
        |job| job["job"] == json!(job_id) && job["stage"] == json!("cancelled"),
    );
    let verified = farm_job["verified"].as_u64().unwrap_or(0);
    assert!(
        verified >= 1,
        "P-BB-23-5: first verified frame must survive cancel: {farm_job}"
    );
    assert!(
        verified < frames.len() as u64,
        "P-BB-23-5: cancel must stop the sequence before all frames complete: {farm_job}"
    );

    cluster
        .home
        .wait_status(
            Duration::from_secs(20),
            "worker idle after cancelled sequence",
            |status| {
                farm_worker(status, &wid).is_some_and(|worker| {
                    worker["state"] == json!("idle")
                        && worker["leased"].as_array().is_some_and(Vec::is_empty)
                })
            },
        )
        .unwrap_or_else(|error| {
            panic!(
                "P-BB-23-5: worker stuck after cancel: {error:#}\n{}",
                cluster.home.dump_logs()
            )
        });

    let broker_pids: BTreeSet<u32> = cluster.workers[0].broker_pids().into_iter().collect();
    for pid in runtime_pids(&cluster.workers[0].sb.runtime_dir) {
        if broker_pids.contains(&pid) {
            continue;
        }
        let cmdline = pid_cmdline(pid);
        assert!(
            !cmdline.contains("--render-child")
                && !cmdline.contains("ba-cycles-worker")
                && !cmdline.contains("--serve"),
            "P-BB-23-5: orphaned render process pid={pid} cmd={cmdline}"
        );
    }

    let entries = dir_entries(&out_dir);
    assert!(!entries.is_empty(), "P-BB-23-5: cancelled run lost verified frames");
    let mut partial_files = Vec::new();
    for name in &entries {
        if name == ".baku-farm-resume.bin" {
            continue;
        }
        assert!(
            !name.contains(".part") && !name.ends_with(".tmp") && !name.starts_with(".tmp"),
            "P-BB-23-5: stray temporary file after cancel: {name}"
        );
        assert!(
            name.starts_with("frame_") && name.ends_with(".png"),
            "P-BB-23-5: unexpected output after cancel: {name}"
        );
        let path = out_dir.join(name);
        check_png(&path, 128, 128, "P-BB-23-5");
        partial_files.push((name.clone(), file_sha256(&path).expect("hash partial frame")));
    }
    assert!(!partial_files.is_empty(), "P-BB-23-5: no verified frame files survived cancel");
    assert!(
        partial_files.len() as u64 <= verified,
        "P-BB-23-5: committed files exceed broker verified count: {farm_job}"
    );
    let sidecar = out_dir.join(".baku-farm-resume.bin");
    let sidecar_bytes =
        fs::read(&sidecar).expect("P-BB-23-5: partial farm output must carry BARS0001 sidecar");
    assert!(
        sidecar_bytes.len() >= 44 && &sidecar_bytes[..8] == b"BARS0001",
        "P-BB-23-5: invalid resume sidecar magic/header"
    );
    let sidecar_count = u32::from_le_bytes(
        sidecar_bytes[40..44]
            .try_into()
            .expect("sidecar frame count bytes"),
    ) as usize;
    assert_eq!(
        sidecar_bytes.len(),
        44 + sidecar_count * 4,
        "P-BB-23-5: resume sidecar payload length"
    );
    assert_eq!(
        sidecar_count,
        partial_files.len(),
        "P-BB-23-5: resume sidecar must list exactly the committed output frames"
    );

    let resumed_out = cluster
        .home
        .sb
        .ba_json(
            "film",
            "render.sequence",
            &json!({
                "out_dir": path_str(&out_dir),
                "frames": frames,
                "width": 128u32,
                "height": 128u32,
                "samples": 4u32,
                "engine": "CYCLES",
                "device": "CPU",
                "worker": wid
            }),
        )
        .expect("resume render.sequence");
    let resumed = ok_json(&resumed_out, "P-BB-23-5");
    assert_eq!(
        resumed["frames_rendered"].as_u64(),
        Some(12),
        "P-BB-23-5: resumed result {resumed}"
    );
    assert_files(&out_dir, &frame_names(&frames, "png"), "P-BB-23-5");
    assert!(
        !sidecar.exists(),
        "P-BB-23-5: resume sidecar must be removed after completion"
    );
    for (name, old_hash) in &partial_files {
        let path = out_dir.join(name);
        check_png(&path, 128, 128, "P-BB-23-5");
        assert_eq!(
            file_sha256(&path).expect("hash resumed frame"),
            *old_hash,
            "P-BB-23-5: resumed run rewrote verified frame {name}"
        );
    }
    for frame in &frames {
        check_png(
            &out_dir.join(format!("frame_{frame:04}.png")),
            128,
            128,
            "P-BB-23-5",
        );
    }
    let resumed_job = wait_farm_job(
        &cluster.home,
        Duration::from_secs(15),
        "resume farm job complete",
        "P-BB-23-5",
        |job| {
            job["session"] == json!("film")
                && job["stage"] == json!("complete")
                && job["verified"] == job["total"]
                && job["total"].as_u64().is_some_and(|total| total < 12)
        },
    );
    assert_eq!(
        resumed_job["total"].as_u64(),
        Some(12 - partial_files.len() as u64),
        "P-BB-23-5: resume must dispatch only missing frames: {resumed_job}"
    );

    let again = ok_json(
        &cluster
            .home
            .sb
            .ba_json("film", "job.cancel", &json!({"job_id": job_id}))
            .expect("cancel terminal job"),
        "P-BB-23-5",
    );
    assert_eq!(
        again["cancelled"].as_bool(),
        Some(false),
        "P-BB-23-5: cancelling terminal job is a no-op: {again}"
    );
    assert_eq!(again["state"].as_str(), Some("cancelled"), "P-BB-23-5: {again}");
    let unknown = cluster
        .home
        .sb
        .ba_json("film", "job.cancel", &json!({"job_id": "job-does-not-exist"}))
        .expect("cancel unknown job");
    let unknown_err = err_envelope(&unknown, "P-BB-23-5", "NOT_FOUND", 3);
    assert!(
        unknown_err["error"]["message"]
            .as_str()
            .is_some_and(|message| !message.is_empty()),
        "P-BB-23-5: unknown cancel error {unknown_err}"
    );
}

/// P-BB-23-8: remote Blood execution on a paired LAN worker returns the
/// baku.run/1 result, pulls a hash-verified raw scene, and renders a follow-up
/// still; --remote-run auto-selects the idle worker.
#[test]
fn p_bb_23_8_remote_run_pull_scene_and_render() {
    let Some(_) = require_cycles("P-BB-23-8") else {
        return;
    };
    require_blood("P-BB-23-8");
    let cluster = cluster_and_scene_with("t23-remote", 1, None, "film", "P-BB-23-8");
    let wid = cluster.worker_ids[0].clone();
    let pulled = cluster.home.sb.path("pulled.blend");
    let still = cluster.home.sb.path("remote-still.png");
    let pulled_s = path_str(&pulled);
    let still_s = path_str(&still);
    let out = cluster
        .home
        .sb
        .run_blood_args(
            "film",
            REMOTE_SCRIPT,
            &[
                "--worker",
                &wid,
                "--pull-scene",
                &pulled_s,
                "--render",
                &still_s,
                "--width",
                "128",
                "--height",
                "128",
                "--samples",
                "1",
                "--no-qa",
            ],
            &[("x", "0.25")],
        )
        .expect("remote Blood run");
    let result = ok_json(&out, "P-BB-23-8");
    assert_eq!(
        result["schema"].as_str(),
        Some("baku.run/1"),
        "P-BB-23-8: {result}"
    );
    assert_eq!(result["ok"].as_bool(), Some(true), "P-BB-23-8: {result}");
    assert_eq!(result["remote"].as_bool(), Some(true), "P-BB-23-8: {result}");
    assert_eq!(
        result["seeder"].as_str(),
        Some(wid.as_str()),
        "P-BB-23-8: pinned worker must be the remote seeder: {result}"
    );
    assert_eq!(
        result["stdout"].as_str().map(str::trim),
        Some("T23_REMOTE_OK"),
        "P-BB-23-8: remote Blood stdout: {result}"
    );
    let artifact = result["artifact_hash"].as_str().unwrap_or("");
    assert_eq!(artifact.len(), 64, "P-BB-23-8: artifact_hash: {result}");
    assert!(
        artifact.bytes().all(|byte| byte.is_ascii_hexdigit()),
        "P-BB-23-8: artifact_hash must be hex: {result}"
    );
    assert!(
        result["input_bundle_bytes"].as_u64().unwrap_or(0) > 0,
        "P-BB-23-8: input bundle bytes: {result}"
    );
    assert_eq!(
        result["input_file_count"].as_u64(),
        Some(0),
        "P-BB-23-8: an inline Blood script with no external assets bundles zero files: {result}"
    );

    let pulled_bytes = fs::read(&pulled).expect("pulled scene file must exist");
    let pulled_json = &result["pulled_scene"];
    let pulled_sha = file_sha256(&pulled).expect("hash pulled scene");
    assert_eq!(
        pulled_json["sha256"].as_str(),
        Some(pulled_sha.as_str()),
        "P-BB-23-8: pulled_scene sha256: {pulled_json}"
    );
    assert_eq!(
        result["scene_sha256"].as_str(),
        Some(pulled_sha.as_str()),
        "P-BB-23-8: scene_sha256 must match pulled file: {result}"
    );
    assert_eq!(
        pulled_json["bytes"].as_u64(),
        Some(pulled_bytes.len() as u64),
        "P-BB-23-8: pulled_scene bytes: {pulled_json}"
    );
    assert_eq!(
        result["raw_scene_bytes"].as_u64(),
        Some(pulled_bytes.len() as u64),
        "P-BB-23-8: raw_scene_bytes: {result}"
    );
    assert!(
        pulled_bytes.starts_with(b"BLENDER") || pulled_bytes.starts_with(&[0x28, 0xb5, 0x2f, 0xfd]),
        "P-BB-23-8: pulled scene magic"
    );
    let blend = read_blend(&pulled).expect("pulled scene must parse as a blend");
    assert!(
        blend.raw_len > 0 && blend.block_count > 0 && blend.version > 0,
        "P-BB-23-8: pulled blend structure {blend:?}"
    );

    assert!(
        result["render"]["path"]
            .as_str()
            .is_some_and(|path| !path.is_empty()),
        "P-BB-23-8: render result path: {result}"
    );
    assert_eq!(result["render"]["width"].as_u64(), Some(128), "P-BB-23-8: {result}");
    assert_eq!(result["render"]["height"].as_u64(), Some(128), "P-BB-23-8: {result}");
    check_png(&still, 128, 128, "P-BB-23-8");

    cluster
        .home
        .wait_status(
            Duration::from_secs(20),
            "worker idle after remote run",
            |status| {
                farm_worker(status, &wid).is_some_and(|worker| {
                    worker["state"] == json!("idle")
                        && worker["leased"].as_array().is_some_and(Vec::is_empty)
                })
            },
        )
        .unwrap_or_else(|error| {
            panic!(
                "P-BB-23-8: worker ineligible after remote run: {error:#}\n{}",
                cluster.home.dump_logs()
            )
        });

    let out2 = cluster
        .home
        .sb
        .run_blood_args(
            "film",
            REMOTE_SCRIPT,
            &[
                "--remote-run",
                "--reset",
                "--width",
                "64",
                "--height",
                "48",
                "--samples",
                "1",
                "--no-qa",
            ],
            &[("x", "-0.25")],
        )
        .expect("auto-selected remote Blood run");
    let result2 = ok_json(&out2, "P-BB-23-8");
    assert_eq!(result2["ok"].as_bool(), Some(true), "P-BB-23-8: {result2}");
    assert_eq!(result2["remote"].as_bool(), Some(true), "P-BB-23-8: {result2}");
    assert_eq!(
        result2["seeder"].as_str(),
        Some(wid.as_str()),
        "P-BB-23-8: auto remote seeder: {result2}"
    );
    assert_eq!(
        result2["stdout"].as_str().map(str::trim),
        Some("T23_REMOTE_OK"),
        "P-BB-23-8: auto remote stdout: {result2}"
    );
}

