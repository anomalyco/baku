//! T23-deep scheduling module p02: remote renderer skip, stride/high/negative
//! frame selection, prime remainder partitioning, multi-camera/samples/format
//! matrix, odd-resolution stride parity PBT, and corrupt-frame resume repair.

use crate::farm_deep_common::*;
use ba_tear_bb::oracles::{ImageStats, file_sha256, image_diff, read_image};
use ba_tear_bb::{
    Bins, FarmCluster, Sandbox, bb_property, require_blood, require_cycles, wait_until_some,
};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::time::Duration;
use tear_pbt::prelude::*;

const PROP: &str = "P-BB-23d-02";

const STRIDE_SCENE: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    s.frame_range(0i32, 1005i32)?
    s.sky(0.08, 0.12, 0.18)?
    let mat = s.material("Mat", baku.pbr(0.85, 0.2, 0.18, 0.05, 0.45))?
    let b = s.box("Cube", 1.2, 1.2, 1.2)?.at(0.0, 0.0, 0.6)?.mat(mat)?
    let _ = b.key_loc(0u32, -1.4, 0.0, 0.6)?
    let _ = b.key_loc(1000u32, -1.4, 0.0, 0.6)?
    let _ = b.key_loc(1005u32, 1.4, 0.0, 0.6)?
    let _ = s.light(baku.point(600.0, 0.15).at(2.0, -2.5, 3.0))?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "Cam",
        camera: baku.camera(42.0).at(0.0, -4.8, 1.8).look_at(0.0, 0.0, 0.6),
    })?
}
"#;

const CAMERA_SCENE: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    s.frame_range(0i32, 8i32)?
    s.sky(0.0, 0.0, 0.0)?
    let red = s.material("RedMat", baku.pbr(0.95, 0.03, 0.03, 0.0, 0.5))?
    let blue = s.material("BlueMat", baku.pbr(0.03, 0.03, 0.95, 0.0, 0.5))?
    let _ = s.box("RedBox", 1.4, 1.4, 1.4)?.at(-2.2, 0.0, 0.7)?.mat(red)?
    let _ = s.sphere("BlueSphere", 0.85, 20u32)?.at(2.2, 0.0, 0.85)?.mat(blue)?
    let _ = s.light(baku.point(900.0, 0.2).at(0.0, -4.0, 4.0))?
    let _ = s.add_camera("CamA", baku.camera(40.0).at(-2.2, -4.0, 1.0).look_at(-2.2, 0.0, 0.7))?
    let _ = s.add_camera("CamB", baku.camera(40.0).at(2.2, -4.0, 1.0).look_at(2.2, 0.0, 0.85))?
    let _ = s.camera("CamB")?.activate()?
}
"#;

const PBT_SCENE: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    s.frame_range(0i32, 40i32)?
    s.sky(0.08, 0.12, 0.18)?
    let mat = s.material("Mat", baku.pbr(0.85, 0.2, 0.18, 0.05, 0.45))?
    let b = s.box("Cube", 1.2, 1.2, 1.2)?.at(0.0, 0.0, 0.6)?.mat(mat)?
    let _ = b.key_loc(0u32, -1.4, 0.0, 0.6)?
    let _ = b.key_loc(40u32, 1.4, 0.0, 0.6)?
    let _ = s.light(baku.point(600.0, 0.15).at(2.0, -2.5, 3.0))?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "Cam",
        camera: baku.camera(42.0).at(0.0, -4.8, 1.8).look_at(0.0, 0.0, 0.6),
    })?
}
"#;

fn make_cluster(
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
    cluster
}

fn render_sequence(sb: &Sandbox, session: &str, params: &Value, prop: &str) -> Value {
    let out = sb
        .ba_json(session, "render.sequence", params)
        .unwrap_or_else(|error| panic!("{prop}: run render.sequence: {error:#}"));
    ok_json(&out, prop)
}

fn render_frame(sb: &Sandbox, session: &str, params: &Value, prop: &str) -> Value {
    let out = sb
        .ba_json(session, "render.frame", params)
        .unwrap_or_else(|error| panic!("{prop}: run render.frame: {error:#}"));
    ok_json(&out, prop)
}

fn png_header(path: &Path, prop: &str) -> (u32, u32, u8, u8) {
    let bytes = fs::read(path)
        .unwrap_or_else(|error| panic!("{prop}: read {}: {error:#}", path.display()));
    assert!(
        bytes.len() >= 33,
        "{prop}: {} too short for a PNG IHDR",
        path.display()
    );
    assert_eq!(
        &bytes[..8],
        b"\x89PNG\r\n\x1a\n",
        "{prop}: {} has a bad PNG signature",
        path.display()
    );
    assert_eq!(
        &bytes[12..16],
        b"IHDR",
        "{prop}: {} missing IHDR chunk",
        path.display()
    );
    let width = u32::from_be_bytes(bytes[16..20].try_into().expect("PNG width bytes"));
    let height = u32::from_be_bytes(bytes[20..24].try_into().expect("PNG height bytes"));
    (width, height, bytes[24], bytes[25])
}

fn assert_image_parity(a: &ImageStats, b: &ImageStats, prop: &str) {
    let diff = image_diff(a, b).unwrap_or_else(|error| panic!("{prop}: image_diff: {error:#}"));
    assert!(
        diff.mae <= 1.0,
        "{prop}: image mae {:.3} > 1.0 (max_err={}, changed_frac={:.4})",
        diff.mae,
        diff.max_err,
        diff.changed_frac
    );
    assert!(
        diff.max_err <= 32,
        "{prop}: image max_err {} > 32 (mae={:.3}, changed_frac={:.4})",
        diff.max_err,
        diff.mae,
        diff.changed_frac
    );
    assert!(
        diff.changed_frac <= 0.05,
        "{prop}: image changed_frac {:.4} > 0.05 (mae={:.3}, max_err={})",
        diff.changed_frac,
        diff.mae,
        diff.max_err
    );
}

fn assert_pinned_lane(job: &Value, wid: &str, total: u64, prop: &str) {
    assert_eq!(
        job["stage"].as_str(),
        Some("complete"),
        "{prop}: pinned job stage: {job}"
    );
    assert_eq!(
        job["total"].as_u64(),
        Some(total),
        "{prop}: pinned job total: {job}"
    );
    assert_eq!(
        job["verified"].as_u64(),
        Some(total),
        "{prop}: pinned job verified: {job}"
    );
    assert_eq!(
        job["home_frames"].as_u64(),
        Some(0),
        "{prop}: pinned job home_frames: {job}"
    );
    let lanes = job["lanes"].as_array().cloned().unwrap_or_default();
    let lane_sum: u64 = lanes
        .iter()
        .map(|lane| lane["verified"].as_u64().unwrap_or(0))
        .sum();
    assert_eq!(
        lane_sum, total,
        "{prop}: pinned lane verified sum must equal total: {job}"
    );
    let lane = lanes
        .iter()
        .find(|lane| lane["id"].as_str() == Some(wid))
        .unwrap_or_else(|| panic!("{prop}: missing pinned lane {wid}: {job}"));
    assert_eq!(
        lane["verified"].as_u64(),
        Some(total),
        "{prop}: pinned lane {wid} verified: {job}"
    );
}

fn assert_job_partition(
    job: &Value,
    total: u64,
    allowed_ids: &[String],
    prop: &str,
) -> (u64, u64) {
    assert_eq!(
        job["stage"].as_str(),
        Some("complete"),
        "{prop}: farm job stage: {job}"
    );
    assert_eq!(
        job["total"].as_u64(),
        Some(total),
        "{prop}: farm job total: {job}"
    );
    assert_eq!(
        job["verified"].as_u64(),
        Some(total),
        "{prop}: farm job verified: {job}"
    );
    let home_frames = job["home_frames"]
        .as_u64()
        .unwrap_or_else(|| panic!("{prop}: missing home_frames: {job}"));
    let lanes = job["lanes"].as_array().cloned().unwrap_or_default();
    let mut lane_sum = 0u64;
    for lane in &lanes {
        let id = lane["id"].as_str().unwrap_or("");
        assert!(
            allowed_ids.iter().any(|allowed| allowed == id),
            "{prop}: unexpected lane id {id:?}: {job}"
        );
        lane_sum += lane["verified"].as_u64().unwrap_or(0);
    }
    assert_eq!(
        home_frames + lane_sum,
        total,
        "{prop}: home_frames + lane.verified must partition total: {job}"
    );
    (home_frames, lane_sum)
}

fn run_farm_sequence_case(
    cluster: &FarmCluster,
    session: &str,
    out_dir: &Path,
    params: &Value,
    expected: &[i32],
    dims: (u32, u32),
) -> (Value, Value) {
    let seen = farm_job_ids(&cluster.home);
    let result = render_sequence(&cluster.home.sb, session, params, PROP);
    let total = expected.len() as u64;
    assert_eq!(
        result["frames_rendered"].as_u64(),
        Some(total),
        "{PROP}: frames_rendered: {result}"
    );
    assert_eq!(
        result["frame_count"].as_u64(),
        Some(total),
        "{PROP}: frame_count: {result}"
    );
    let rows = result["frames"]
        .as_array()
        .unwrap_or_else(|| panic!("{PROP}: detail rows missing: {result}"));
    assert_eq!(rows.len(), expected.len(), "{PROP}: detail row count: {result}");
    for (row, frame) in rows.iter().zip(expected) {
        assert_eq!(
            row["frame"].as_i64(),
            Some(i64::from(*frame)),
            "{PROP}: row order: {rows:?}"
        );
    }
    assert_files(out_dir, &frame_names(expected, "png"), PROP);
    for frame in expected {
        let path = out_dir.join(format!("frame_{frame:04}.png"));
        check_png(&path, dims.0, dims.1, PROP);
    }
    let job = wait_new_complete_job(
        &cluster.home,
        session,
        &seen,
        Duration::from_secs(30),
        PROP,
    );
    let (home_frames, remote_verified) =
        assert_job_partition(&job, total, &cluster.worker_ids, PROP);
    assert!(
        home_frames < total,
        "{PROP}: distributed job must not run entirely on home: {job}"
    );
    assert!(
        remote_verified > 0,
        "{PROP}: distributed job must verify frames on remote lanes: {job}"
    );
    (result, job)
}

fn assert_local_sequence_parity(
    cluster: &FarmCluster,
    session: &str,
    dist_dir: &Path,
    params: &Value,
    expected: &[i32],
    dims: (u32, u32),
) {
    let local_dir = dist_dir.with_file_name(format!(
        "{}-local",
        dist_dir
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("out")
    ));
    let mut local_params = params.clone();
    local_params["out_dir"] = json!(path_str(&local_dir));
    local_params["worker"] = json!("home");
    let local_res = render_sequence(&cluster.home.sb, session, &local_params, PROP);
    assert_eq!(
        local_res["frames_rendered"].as_u64(),
        Some(expected.len() as u64),
        "{PROP}: local frames_rendered: {local_res}"
    );
    assert_files(&local_dir, &frame_names(expected, "png"), PROP);
    for frame in expected {
        let name = format!("frame_{frame:04}.png");
        let dist_stats = check_png(&dist_dir.join(&name), dims.0, dims.1, PROP);
        let local_stats = check_png(&local_dir.join(&name), dims.0, dims.1, PROP);
        assert_image_parity(&dist_stats, &local_stats, PROP);
    }
}

fn local_frame_matches(
    sb: &Sandbox,
    session: &str,
    request: &Value,
    dist_path: &Path,
) {
    let dist_stats = read_image(dist_path)
        .unwrap_or_else(|error| panic!("{PROP}: read {}: {error:#}", dist_path.display()));
    let local_name = dist_path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("frame.png");
    let local_path = sb.path(format!("local-{local_name}"));
    let mut params = request.clone();
    params["path"] = json!(path_str(&local_path));
    params["worker"] = json!("home");
    params["attach"] = json!("none");
    let result = render_frame(sb, session, &params, PROP);
    assert_eq!(
        result["frame"].as_i64(),
        request["frame"].as_i64(),
        "{PROP}: local parity frame: {result}"
    );
    let local_stats = read_image(&local_path)
        .unwrap_or_else(|error| panic!("{PROP}: read {}: {error:#}", local_path.display()));
    assert_eq!(
        (local_stats.width, local_stats.height),
        (dist_stats.width, dist_stats.height),
        "{PROP}: local parity dimensions for {}",
        dist_path.display()
    );
    assert_image_parity(&dist_stats, &local_stats, PROP);
}

fn assert_distinct_frames(dir: &Path, expected: &[i32], prop: &str) {
    let mut hashes = BTreeSet::new();
    for frame in expected {
        let path = dir.join(format!("frame_{frame:04}.png"));
        let hash = file_sha256(&path)
            .unwrap_or_else(|error| panic!("{prop}: hash {}: {error:#}", path.display()));
        hashes.insert(hash);
    }
    assert_eq!(
        hashes.len(),
        expected.len(),
        "{prop}: animated frames must be distinct in {}",
        dir.display()
    );
}

fn parse_resume_frames(out_dir: &Path, prop: &str) -> Vec<i32> {
    let path = out_dir.join(RESUME_SIDECAR);
    let bytes = fs::read(&path)
        .unwrap_or_else(|error| panic!("{prop}: read {}: {error:#}", path.display()));
    assert!(
        bytes.len() >= 44,
        "{prop}: resume sidecar too short: {} bytes",
        bytes.len()
    );
    assert_eq!(&bytes[..8], b"BARS0001", "{prop}: resume sidecar magic");
    let count = u32::from_le_bytes(bytes[40..44].try_into().expect("sidecar count bytes")) as usize;
    assert_eq!(
        bytes.len(),
        44 + count * 4,
        "{prop}: resume sidecar payload length"
    );
    let frames: Vec<i32> = bytes[44..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| i32::from_le_bytes(*chunk))
        .collect();
    assert_eq!(frames.len(), count, "{prop}: resume sidecar count");
    frames
}

fn inspect_snapshot(sb: &Sandbox, session: &str) -> Value {
    let out = sb
        .ba_json(session, "scene.inspect", &json!({}))
        .expect("scene.inspect");
    let inspect = ok_json(&out, PROP);
    json!({
        "engine": inspect["engine"],
        "frame_current": inspect["frame_current"],
        "resolution": inspect["resolution"],
        "samples": inspect["samples"],
        "camera": inspect["camera"],
    })
}

fn assert_channel_dominance(stats: &ImageStats, dominant: usize, prop: &str) {
    let means = stats.mean_rgb;
    let strong = means[dominant];
    let other_max = means
        .iter()
        .enumerate()
        .filter_map(|(index, &value)| (index != dominant).then_some(value))
        .fold(0.0f64, f64::max);
    assert!(
        strong > 2.0,
        "{prop}: image too dark for channel dominance (mean_rgb={means:?})"
    );
    assert!(
        strong > other_max * 2.0,
        "{prop}: channel {dominant} is not dominant (mean_rgb={means:?})"
    );
}

/// P-BB-23d-02: render.frame pinned to a paired worker, --farm auto-selection,
/// and a single-frame pinned render.sequence must render remotely without ever
/// invoking the home machine's local renderer; the same single-frame sequence
/// without a worker stays local and creates no farm job.
#[test]
fn p_bb_23d_02_remote_render_frame_skips_home_renderer() {
    let Some(real) = require_cycles(PROP) else {
        return;
    };
    require_blood(PROP);
    let slow = SlowCyclesRuntime::new(&real, 0.0, "skip").expect("build slow cycles runtime");
    let cluster = make_cluster("t23p02-skip", 1, Some(slow.bins.clone()), "film", PROP);
    install_scene(&cluster.home.sb, "film", PROP, ANIM_CUBE_BLOOD);
    let home = &cluster.home;
    let w0 = &cluster.workers[0];
    let wid0 = cluster.worker_ids[0].clone();

    clear_node_cycles_invocations(&home.sb);
    clear_node_cycles_invocations(&w0.sb);
    let seen = farm_job_ids(home);
    let pinned_png = home.sb.path("pinned-frame3.png");
    let pinned = render_frame(
        &home.sb,
        "film",
        &json!({
            "path": path_str(&pinned_png),
            "frame": 3i32,
            "width": 131u32,
            "height": 127u32,
            "samples": 1u32,
            "engine": "CYCLES",
            "device": "CPU",
            "worker": wid0,
            "attach": "none"
        }),
        PROP,
    );
    assert_eq!(pinned["frame"].as_i64(), Some(3), "{PROP}: {pinned}");
    assert_eq!(pinned["width"].as_u64(), Some(131), "{PROP}: {pinned}");
    assert_eq!(pinned["height"].as_u64(), Some(127), "{PROP}: {pinned}");
    assert_eq!(pinned["engine"].as_str(), Some("CYCLES"), "{PROP}: {pinned}");
    assert_eq!(pinned["device"].as_str(), Some("CPU"), "{PROP}: {pinned}");
    assert_eq!(
        pinned["first_render_in_session"].as_bool(),
        Some(false),
        "{PROP}: remote-only frame must not claim home's first render: {pinned}"
    );
    assert!(
        !pinned["warnings"]
            .to_string()
            .contains("Rendered locally"),
        "{PROP}: pinned frame must not fall back locally: {pinned}"
    );
    check_png(&pinned_png, 131, 127, PROP);
    let pinned_job = wait_new_complete_job(home, "film", &seen, Duration::from_secs(20), PROP);
    assert_pinned_lane(&pinned_job, &wid0, 1, PROP);
    assert_eq!(
        node_cycles_invocations(&home.sb),
        0,
        "{PROP}: pinned frame invoked the home cycles renderer"
    );
    assert!(
        node_cycles_invocations(&w0.sb) >= 1,
        "{PROP}: pinned frame did not invoke the worker cycles renderer"
    );

    let w0_before_farm = node_cycles_invocations(&w0.sb);
    let seen_farm = farm_job_ids(home);
    let farm_png = home.sb.path("farm-frame3.png");
    let farm = render_frame(
        &home.sb,
        "film",
        &json!({
            "path": path_str(&farm_png),
            "frame": 3i32,
            "width": 128u32,
            "height": 128u32,
            "samples": 1u32,
            "engine": "CYCLES",
            "device": "CPU",
            "farm": true,
            "attach": "none"
        }),
        PROP,
    );
    assert_eq!(farm["frame"].as_i64(), Some(3), "{PROP}: {farm}");
    assert_eq!(
        farm["first_render_in_session"].as_bool(),
        Some(false),
        "{PROP}: remote --farm frame must not claim home's first render: {farm}"
    );
    check_png(&farm_png, 128, 128, PROP);
    let farm_job = wait_new_complete_job(home, "film", &seen_farm, Duration::from_secs(20), PROP);
    assert_pinned_lane(&farm_job, &wid0, 1, PROP);
    assert_eq!(
        node_cycles_invocations(&home.sb),
        0,
        "{PROP}: --farm frame invoked the home cycles renderer"
    );
    assert!(
        node_cycles_invocations(&w0.sb) > w0_before_farm,
        "{PROP}: --farm frame did not invoke the worker cycles renderer"
    );

    let local_png = home.sb.path("local-frame3.png");
    let local_before = node_cycles_invocations(&home.sb);
    let local = render_frame(
        &home.sb,
        "film",
        &json!({
            "path": path_str(&local_png),
            "frame": 3i32,
            "width": 131u32,
            "height": 127u32,
            "samples": 1u32,
            "engine": "CYCLES",
            "device": "CPU",
            "worker": "home",
            "attach": "none"
        }),
        PROP,
    );
    assert_eq!(local["width"].as_u64(), Some(131), "{PROP}: {local}");
    assert_eq!(
        local["first_render_in_session"].as_bool(),
        Some(true),
        "{PROP}: local render.frame must claim the first home render: {local}"
    );
    assert!(
        node_cycles_invocations(&home.sb) > local_before,
        "{PROP}: local render.frame did not invoke the home cycles renderer"
    );
    let pinned_stats = read_image(&pinned_png).expect("read pinned frame");
    let local_stats = check_png(&local_png, 131, 127, PROP);
    assert_image_parity(&pinned_stats, &local_stats, PROP);

    clear_node_cycles_invocations(&home.sb);
    let seen_single = farm_job_ids(home);
    let single_pinned_dir = home.sb.path("seq-single-pinned");
    let single_pinned = render_sequence(
        &home.sb,
        "film",
        &json!({
            "out_dir": path_str(&single_pinned_dir),
            "frame_start": 3i32,
            "frame_end": 3i32,
            "frame_step": 1i32,
            "width": 131u32,
            "height": 127u32,
            "samples": 1u32,
            "engine": "CYCLES",
            "device": "CPU",
            "worker": wid0,
            "detail": true
        }),
        PROP,
    );
    assert_eq!(
        single_pinned["frames_rendered"].as_u64(),
        Some(1),
        "{PROP}: {single_pinned}"
    );
    assert_eq!(
        single_pinned["frame_count"].as_u64(),
        Some(1),
        "{PROP}: {single_pinned}"
    );
    assert_eq!(
        single_pinned["frames"][0]["frame"].as_i64(),
        Some(3),
        "{PROP}: {single_pinned}"
    );
    assert_files(
        &single_pinned_dir,
        &frame_names(&[3], "png"),
        PROP,
    );
    check_png(&single_pinned_dir.join("frame_0003.png"), 131, 127, PROP);
    let single_job =
        wait_new_complete_job(home, "film", &seen_single, Duration::from_secs(20), PROP);
    assert_pinned_lane(&single_job, &wid0, 1, PROP);
    assert_eq!(
        node_cycles_invocations(&home.sb),
        0,
        "{PROP}: pinned single-frame sequence invoked the home renderer"
    );

    clear_node_cycles_invocations(&home.sb);
    clear_node_cycles_invocations(&cluster.workers[0].sb);
    let jobs_before_local_single = farm_job_ids(home);
    let single_local_dir = home.sb.path("seq-single-local");
    let single_local = render_sequence(
        &home.sb,
        "film",
        &json!({
            "out_dir": path_str(&single_local_dir),
            "frame_start": 3i32,
            "frame_end": 3i32,
            "frame_step": 1i32,
            "width": 131u32,
            "height": 127u32,
            "samples": 1u32,
            "engine": "CYCLES",
            "device": "CPU",
            "detail": true
        }),
        PROP,
    );
    assert_eq!(
        single_local["frames_rendered"].as_u64(),
        Some(1),
        "{PROP}: {single_local}"
    );
    assert_eq!(
        single_local["frames"][0]["frame"].as_i64(),
        Some(3),
        "{PROP}: {single_local}"
    );
    assert_eq!(
        single_local
            .pointer("/farm_ineligibility/reason")
            .and_then(Value::as_str),
        Some("single_frame"),
        "{PROP}: unpinned single-frame sequence must report local fallback: {single_local}"
    );
    assert_files(&single_local_dir, &frame_names(&[3], "png"), PROP);
    check_png(&single_local_dir.join("frame_0003.png"), 131, 127, PROP);
    assert!(
        node_cycles_invocations(&home.sb) >= 1 || !cycles_worker_pids(home).is_empty(),
        "{PROP}: unpinned single-frame sequence must render on home"
    );
    assert_eq!(
        node_cycles_invocations(&cluster.workers[0].sb),
        0,
        "{PROP}: unpinned single-frame sequence must not invoke remote worker"
    );
    assert_eq!(
        farm_job_ids(home),
        jobs_before_local_single,
        "{PROP}: unpinned single-frame sequence must not create a farm job"
    );
}

/// P-BB-23d-02: frame stride (2/3/5), sparse step beyond the range, frame 0,
/// high frame numbers around 1001..=1005, and negative frames all produce the
/// exact canonical file set, valid distinct PNGs, and local parity.
#[test]
fn p_bb_23d_02_stride_high_zero_and_negative_frames() {
    let Some(_) = require_cycles(PROP) else {
        return;
    };
    require_blood(PROP);
    let cluster = make_cluster("t23p02-stride", 2, None, "film", PROP);
    install_scene(&cluster.home.sb, "film", PROP, STRIDE_SCENE);
    let home = &cluster.home;
    let wid0 = cluster.worker_ids[0].clone();
    let dims = (128u32, 128u32);
    let (width, height) = dims;
    let base = |out_dir: &Path| {
        json!({
            "out_dir": path_str(out_dir),
            "width": width,
            "height": height,
            "samples": 1u32,
            "engine": "CYCLES",
            "device": "CPU",
            "detail": true
        })
    };

    for (label, step, expected) in [
        ("step2", 2i32, vec![0i32, 2, 4, 6, 8, 10]),
        ("step3", 3i32, vec![0i32, 3, 6, 9]),
        ("step5", 5i32, vec![0i32, 5, 10]),
    ] {
        let out_dir = home.sb.path(format!("seq-{label}"));
        let mut params = base(&out_dir);
        params["frame_start"] = json!(0i32);
        params["frame_end"] = json!(10i32);
        params["frame_step"] = json!(step);
        run_farm_sequence_case(&cluster, "film", &out_dir, &params, &expected, dims);
        assert_local_sequence_parity(&cluster, "film", &out_dir, &params, &expected, dims);
    }

    let step_gt_dir = home.sb.path("seq-step-gt-range");
    let mut step_gt_params = base(&step_gt_dir);
    step_gt_params["frame_start"] = json!(2i32);
    step_gt_params["frame_end"] = json!(5i32);
    step_gt_params["frame_step"] = json!(10i32);
    step_gt_params["worker"] = json!(wid0);
    run_farm_sequence_case(
        &cluster,
        "film",
        &step_gt_dir,
        &step_gt_params,
        &[2],
        dims,
    );
    assert_local_sequence_parity(
        &cluster,
        "film",
        &step_gt_dir,
        &step_gt_params,
        &[2],
        dims,
    );

    let high_dir = home.sb.path("seq-high");
    let high_frames = [1001i32, 1002, 1003, 1004, 1005];
    let mut high_params = base(&high_dir);
    high_params["frames"] = json!(high_frames);
    run_farm_sequence_case(
        &cluster,
        "film",
        &high_dir,
        &high_params,
        &high_frames,
        dims,
    );
    assert_local_sequence_parity(
        &cluster,
        "film",
        &high_dir,
        &high_params,
        &high_frames,
        dims,
    );
    assert_distinct_frames(&high_dir, &high_frames, PROP);

    let neg_dir = home.sb.path("seq-negative");
    let neg_frames = [-2i32, 0, 2];
    let mut neg_params = base(&neg_dir);
    neg_params["frames"] = json!(neg_frames);
    run_farm_sequence_case(
        &cluster,
        "film",
        &neg_dir,
        &neg_params,
        &neg_frames,
        dims,
    );
    assert_local_sequence_parity(
        &cluster,
        "film",
        &neg_dir,
        &neg_params,
        &neg_frames,
        dims,
    );
    assert!(
        neg_dir.join("frame_-002.png").is_file(),
        "{PROP}: negative frame must use the canonical frame_-002.png filename"
    );
}

/// P-BB-23d-02: prime-length sequences (7, 11, 13) split across two and then
/// three workers with a slow cycles worker; every frame is verified exactly
/// once, the job partition sums to total, and no temp/sidecar files remain.
#[test]
fn p_bb_23d_02_prime_chunk_remainders_across_two_and_three_workers() {
    let Some(real) = require_cycles(PROP) else {
        return;
    };
    require_blood(PROP);
    let slow = SlowCyclesRuntime::new(&real, 0.0, "prime").expect("build slow cycles runtime");
    let mut cluster = make_cluster("t23p02-prime", 2, Some(slow.bins.clone()), "film", PROP);
    install_scene(&cluster.home.sb, "film", PROP, ANIM_CUBE_BLOOD);
    for node in std::iter::once(&cluster.home).chain(cluster.workers.iter()) {
        set_node_cycles_delay(&node.sb, 0.15);
    }
    let home = &cluster.home;
    let dims = (128u32, 128u32);
    let (width, height) = dims;

    let case_a_dir = home.sb.path("prime-7");
    let case_a = json!({
        "out_dir": path_str(&case_a_dir),
        "frame_start": 0i32,
        "frame_end": 6i32,
        "frame_step": 1i32,
        "width": width,
        "height": height,
        "samples": 1u32,
        "engine": "CYCLES",
        "device": "CPU",
        "detail": true
    });
    let expected_a: Vec<i32> = (0..=6).collect();
    run_farm_sequence_case(&cluster, "film", &case_a_dir, &case_a, &expected_a, dims);
    assert_distinct_frames(&case_a_dir, &expected_a, PROP);
    local_frame_matches(
        &home.sb,
        "film",
        &json!({"frame": 0i32, "width": width, "height": height, "samples": 1u32, "engine": "CYCLES", "device": "CPU"}),
        &case_a_dir.join("frame_0000.png"),
    );

    let case_b_dir = home.sb.path("prime-11");
    let case_b = json!({
        "out_dir": path_str(&case_b_dir),
        "frames": [0i32, 2, 4, 6, 8, 10, 12, 1, 3, 5, 7],
        "width": width,
        "height": height,
        "samples": 1u32,
        "engine": "CYCLES",
        "device": "CPU",
        "detail": true
    });
    let expected_b = vec![0i32, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12];
    run_farm_sequence_case(&cluster, "film", &case_b_dir, &case_b, &expected_b, dims);
    assert_distinct_frames(&case_b_dir, &expected_b, PROP);
    local_frame_matches(
        &home.sb,
        "film",
        &json!({"frame": 12i32, "width": width, "height": height, "samples": 1u32, "engine": "CYCLES", "device": "CPU"}),
        &case_b_dir.join("frame_0012.png"),
    );

    let third = cluster.add_worker().expect("add third worker");
    cluster
        .pair_worker("film", third)
        .expect("pair third worker");
    cluster
        .wait_remote_workers_idle(Duration::from_secs(90))
        .unwrap_or_else(|error| {
            panic!(
                "{PROP}: wait three workers idle: {error:#}\n{}",
                cluster.home.dump_logs()
            )
        });
    set_node_cycles_delay(&cluster.workers[third].sb, 0.15);
    let home = &cluster.home;

    let case_c_dir = home.sb.path("prime-13");
    let mut listed_c: Vec<i32> = (0..=12).rev().collect();
    listed_c.push(6);
    listed_c.push(0);
    let case_c = json!({
        "out_dir": path_str(&case_c_dir),
        "frames": listed_c,
        "width": width,
        "height": height,
        "samples": 1u32,
        "engine": "CYCLES",
        "device": "CPU",
        "detail": true
    });
    let expected_c: Vec<i32> = (0..=12).collect();
    run_farm_sequence_case(&cluster, "film", &case_c_dir, &case_c, &expected_c, dims);
    assert_distinct_frames(&case_c_dir, &expected_c, PROP);
    local_frame_matches(
        &home.sb,
        "film",
        &json!({"frame": 6i32, "width": width, "height": height, "samples": 1u32, "engine": "CYCLES", "device": "CPU"}),
        &case_c_dir.join("frame_0006.png"),
    );
    for node in std::iter::once(&cluster.home).chain(cluster.workers.iter()) {
        set_node_cycles_delay(&node.sb, 0.0);
    }
    cluster
        .home
        .wait_status(
            Duration::from_secs(30),
            "all three workers idle after prime sequences",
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
                "{PROP}: workers did not return idle: {error:#}\n{}",
                cluster.home.dump_logs()
            )
        });
}

/// P-BB-23d-02: two-camera red/blue scene renders parities on W0/W1 vs local,
/// samples 1 vs 4, tiny pinned 32x24 bypassing the auto size floor vs auto
/// small fallback, and clean refusal envelopes for unsupported presets,
/// formats, engines, and camera names.
#[test]
fn p_bb_23d_02_multi_camera_samples_and_format_matrix() {
    let Some(_) = require_cycles(PROP) else {
        return;
    };
    require_blood(PROP);
    let cluster = make_cluster("t23p02-cam", 2, None, "film", PROP);
    install_scene(&cluster.home.sb, "film", PROP, CAMERA_SCENE);
    let home = &cluster.home;
    let wid0 = cluster.worker_ids[0].clone();
    let wid1 = cluster.worker_ids[1].clone();
    let initial = inspect_snapshot(&home.sb, "film");
    assert_eq!(
        initial["camera"].as_str(),
        Some("CamB"),
        "{PROP}: initial active camera: {initial}"
    );
    assert_eq!(
        initial["engine"].as_str(),
        Some("CYCLES"),
        "{PROP}: initial engine: {initial}"
    );

    let cam_a_dir = home.sb.path("cam-a-dist");
    let cam_a_params = json!({
        "out_dir": path_str(&cam_a_dir),
        "frames": [0i32, 1],
        "width": 131u32,
        "height": 127u32,
        "samples": 1u32,
        "engine": "CYCLES",
        "device": "CPU",
        "worker": wid0,
        "camera": "CamA",
        "detail": true
    });
    let (cam_a_res, cam_a_job) = run_farm_sequence_case(
        &cluster,
        "film",
        &cam_a_dir,
        &cam_a_params,
        &[0, 1],
        (131, 127),
    );
    assert_pinned_lane(&cam_a_job, &wid0, 2, PROP);
    assert_eq!(
        cam_a_res["samples"].as_u64(),
        Some(1),
        "{PROP}: CamA samples: {cam_a_res}"
    );
    let cam_a_stats = check_png(&cam_a_dir.join("frame_0000.png"), 131, 127, PROP);
    assert_channel_dominance(&cam_a_stats, 0, PROP);

    let cam_b_dir = home.sb.path("cam-b-dist");
    let cam_b_params = json!({
        "out_dir": path_str(&cam_b_dir),
        "frames": [0i32, 1],
        "width": 131u32,
        "height": 127u32,
        "samples": 1u32,
        "engine": "CYCLES",
        "device": "CPU",
        "worker": wid1,
        "camera": "CamB",
        "detail": true
    });
    let (cam_b_res, cam_b_job) = run_farm_sequence_case(
        &cluster,
        "film",
        &cam_b_dir,
        &cam_b_params,
        &[0, 1],
        (131, 127),
    );
    assert_pinned_lane(&cam_b_job, &wid1, 2, PROP);
    assert_eq!(
        cam_b_res["samples"].as_u64(),
        Some(1),
        "{PROP}: CamB samples: {cam_b_res}"
    );
    let cam_b_stats = check_png(&cam_b_dir.join("frame_0000.png"), 131, 127, PROP);
    assert_channel_dominance(&cam_b_stats, 2, PROP);
    let camera_diff = image_diff(&cam_a_stats, &cam_b_stats).expect("camera image_diff");
    assert!(
        camera_diff.changed_frac > 0.02,
        "{PROP}: CamA and CamB must see different content: {camera_diff:?}"
    );

    local_frame_matches(
        &home.sb,
        "film",
        &json!({"frame": 0i32, "width": 131u32, "height": 127u32, "samples": 1u32, "engine": "CYCLES", "device": "CPU", "camera": "CamA"}),
        &cam_a_dir.join("frame_0000.png"),
    );
    local_frame_matches(
        &home.sb,
        "film",
        &json!({"frame": 0i32, "width": 131u32, "height": 127u32, "samples": 1u32, "engine": "CYCLES", "device": "CPU", "camera": "CamB"}),
        &cam_b_dir.join("frame_0000.png"),
    );

    let samples_dir = home.sb.path("cam-samples4");
    let samples_params = json!({
        "out_dir": path_str(&samples_dir),
        "frames": [0i32, 1],
        "width": 131u32,
        "height": 127u32,
        "samples": 4u32,
        "engine": "CYCLES",
        "device": "CPU",
        "worker": wid0,
        "camera": "CamA",
        "detail": true
    });
    let (samples_res, samples_job) = run_farm_sequence_case(
        &cluster,
        "film",
        &samples_dir,
        &samples_params,
        &[0, 1],
        (131, 127),
    );
    assert_pinned_lane(&samples_job, &wid0, 2, PROP);
    assert_eq!(
        samples_res["samples"].as_u64(),
        Some(4),
        "{PROP}: samples=4 result: {samples_res}"
    );
    local_frame_matches(
        &home.sb,
        "film",
        &json!({"frame": 0i32, "width": 131u32, "height": 127u32, "samples": 4u32, "engine": "CYCLES", "device": "CPU", "camera": "CamA"}),
        &samples_dir.join("frame_0000.png"),
    );

    let tiny_dir = home.sb.path("cam-tiny-pinned");
    let tiny_params = json!({
        "out_dir": path_str(&tiny_dir),
        "frames": [0i32, 1],
        "width": 32u32,
        "height": 24u32,
        "samples": 1u32,
        "engine": "CYCLES",
        "device": "CPU",
        "worker": wid1,
        "camera": "CamA",
        "detail": true
    });
    let (tiny_res, tiny_job) = run_farm_sequence_case(
        &cluster,
        "film",
        &tiny_dir,
        &tiny_params,
        &[0, 1],
        (32, 24),
    );
    assert_pinned_lane(&tiny_job, &wid1, 2, PROP);
    assert_eq!(
        tiny_res["resolution"],
        json!([32, 24, 100]),
        "{PROP}: tiny pinned resolution: {tiny_res}"
    );

    let small_jobs_before = farm_job_ids(home);
    let small_dir = home.sb.path("cam-small-auto");
    let small_res = render_sequence(
        &home.sb,
        "film",
        &json!({
            "out_dir": path_str(&small_dir),
            "frames": [0i32, 1],
            "width": 32u32,
            "height": 24u32,
            "samples": 1u32,
            "engine": "CYCLES",
            "device": "CPU",
            "camera": "CamA",
            "detail": true
        }),
        PROP,
    );
    assert_eq!(
        small_res["frames_rendered"].as_u64(),
        Some(2),
        "{PROP}: auto small sequence: {small_res}"
    );
    assert_eq!(
        small_res
            .pointer("/farm_ineligibility/reason")
            .and_then(Value::as_str),
        Some("small"),
        "{PROP}: auto tiny sequence must fall back locally as small: {small_res}"
    );
    assert_files(&small_dir, &frame_names(&[0, 1], "png"), PROP);
    check_png(&small_dir.join("frame_0000.png"), 32, 24, PROP);
    check_png(&small_dir.join("frame_0001.png"), 32, 24, PROP);
    assert_eq!(
        farm_job_ids(home),
        small_jobs_before,
        "{PROP}: auto small sequence must not create a farm job"
    );

    let missing_dir = home.sb.path("cam-missing-out");
    let missing_out = home
        .sb
        .ba_json(
            "film",
            "render.sequence",
            &json!({
                "out_dir": path_str(&missing_dir),
                "frames": [0i32, 1],
                "width": 131u32,
                "height": 127u32,
                "samples": 1u32,
                "engine": "CYCLES",
                "device": "CPU",
                "camera": "NoSuchCamera"
            }),
        )
        .expect("render.sequence missing camera");
    let missing_err = err_envelope_code(&missing_out, PROP, "NOT_FOUND", 3);
    assert_eq!(
        missing_err
            .pointer("/error/details/camera")
            .and_then(Value::as_str),
        Some("NoSuchCamera"),
        "{PROP}: missing camera detail: {missing_err}"
    );
    assert!(
        dir_entries(&missing_dir).is_empty(),
        "{PROP}: missing camera wrote output files"
    );

    let mesh_dir = home.sb.path("cam-mesh-out");
    let mesh_out = home
        .sb
        .ba_json(
            "film",
            "render.sequence",
            &json!({
                "out_dir": path_str(&mesh_dir),
                "frames": [0i32, 1],
                "width": 131u32,
                "height": 127u32,
                "samples": 1u32,
                "engine": "CYCLES",
                "device": "CPU",
                "camera": "RedBox"
            }),
        )
        .expect("render.sequence mesh camera");
    let mesh_err = err_envelope_code(&mesh_out, PROP, "VALIDATION_ERROR", 2);
    assert!(
        mesh_err
            .pointer("/error/message")
            .and_then(Value::as_str)
            .is_some_and(|message| message.contains("not a camera")),
        "{PROP}: mesh camera message: {mesh_err}"
    );
    assert!(
        dir_entries(&mesh_dir).is_empty(),
        "{PROP}: mesh camera wrote output files"
    );

    let preset_path = home.sb.path("blocked-preset.png");
    let preset_out = home
        .sb
        .ba_json(
            "film",
            "render.frame",
            &json!({
                "path": path_str(&preset_path),
                "frame": 0i32,
                "width": 64u32,
                "height": 48u32,
                "samples": 1u32,
                "preset": "workbench",
                "farm": true
            }),
        )
        .expect("render.frame preset refusal");
    let preset_err = err_envelope_code(&preset_out, PROP, "VALIDATION_ERROR", 2);
    assert!(
        preset_err
            .pointer("/error/message")
            .and_then(Value::as_str)
            .is_some_and(|message| message.contains("preset")),
        "{PROP}: preset refusal message: {preset_err}"
    );
    assert!(
        preset_err
            .pointer("/error/fix_hint")
            .and_then(Value::as_str)
            .is_some_and(|hint| !hint.is_empty()),
        "{PROP}: preset refusal must carry a fix hint: {preset_err}"
    );
    assert!(!preset_path.exists(), "{PROP}: preset refusal wrote a file");

    let jpeg_path = home.sb.path("blocked-farm.jpg");
    let jpeg_out = home
        .sb
        .ba_json(
            "film",
            "render.frame",
            &json!({
                "path": path_str(&jpeg_path),
                "frame": 0i32,
                "width": 64u32,
                "height": 48u32,
                "samples": 1u32,
                "engine": "CYCLES",
                "device": "CPU",
                "worker": wid0,
                "file_format": "JPEG",
                "attach": "none"
            }),
        )
        .expect("render.frame farm JPEG refusal");
    let jpeg_err = err_envelope_code(&jpeg_out, PROP, "VALIDATION_ERROR", 2);
    let jpeg_message = jpeg_err
        .pointer("/error/message")
        .and_then(Value::as_str)
        .unwrap_or("");
    assert!(
        jpeg_message.contains("JPEG")
            && jpeg_message
                .contains("Farm rendering supports PNG, OPEN_EXR and OPEN_EXR_MULTILAYER"),
        "{PROP}: farm JPEG refusal message: {jpeg_err}"
    );
    assert!(
        jpeg_err
            .pointer("/error/fix_hint")
            .and_then(Value::as_str)
            .is_some_and(|hint| !hint.is_empty()),
        "{PROP}: farm JPEG refusal must carry a fix hint: {jpeg_err}"
    );
    assert!(!jpeg_path.exists(), "{PROP}: farm JPEG refusal wrote a file");

    let wb_path = home.sb.path("blocked-wb.png");
    let wb_out = home
        .sb
        .ba_json(
            "film",
            "render.frame",
            &json!({
                "path": path_str(&wb_path),
                "frame": 0i32,
                "width": 64u32,
                "height": 48u32,
                "samples": 1u32,
                "engine": "BLENDER_WORKBENCH",
                "device": "CPU",
                "worker": wid0,
                "attach": "none"
            }),
        )
        .expect("render.frame farm workbench refusal");
    let wb_err = err_envelope_code(&wb_out, PROP, "INVALID_STATE", 5);
    assert_eq!(
        wb_err
            .pointer("/error/details/reason")
            .and_then(Value::as_str),
        Some("not_cycles"),
        "{PROP}: pinned workbench reason: {wb_err}"
    );
    assert!(!wb_path.exists(), "{PROP}: pinned workbench refusal wrote a file");

    let wb_seq_dir = home.sb.path("blocked-wb-seq");
    let wb_seq_out = home
        .sb
        .ba_json(
            "film",
            "render.sequence",
            &json!({
                "out_dir": path_str(&wb_seq_dir),
                "frames": [0i32, 1],
                "width": 64u32,
                "height": 48u32,
                "samples": 1u32,
                "engine": "BLENDER_WORKBENCH",
                "device": "CPU",
                "worker": wid0,
                "detail": true
            }),
        )
        .expect("render.sequence pinned workbench refusal");
    let wb_seq_err = err_envelope_code(&wb_seq_out, PROP, "INVALID_STATE", 5);
    assert_eq!(
        wb_seq_err
            .pointer("/error/details/reason")
            .and_then(Value::as_str),
        Some("not_cycles"),
        "{PROP}: pinned workbench sequence reason: {wb_seq_err}"
    );
    assert!(
        dir_entries(&wb_seq_dir).is_empty(),
        "{PROP}: pinned workbench sequence wrote files"
    );

    let jpeg_seq_dir = home.sb.path("blocked-jpeg-seq");
    let jpeg_seq_out = home
        .sb
        .ba_json(
            "film",
            "render.sequence",
            &json!({
                "out_dir": path_str(&jpeg_seq_dir),
                "frames": [0i32, 1],
                "width": 131u32,
                "height": 127u32,
                "samples": 1u32,
                "engine": "CYCLES",
                "device": "CPU",
                "file_format": "JPEG"
            }),
        )
        .expect("render.sequence JPEG refusal");
    let jpeg_seq_err = err_envelope_code(&jpeg_seq_out, PROP, "VALIDATION_ERROR", 2);
    assert!(
        jpeg_seq_err
            .pointer("/error/message")
            .and_then(Value::as_str)
            .is_some_and(|message| message.contains("file_format") && message.contains("JPEG")),
        "{PROP}: sequence JPEG refusal message: {jpeg_seq_err}"
    );
    assert!(
        jpeg_seq_err
            .pointer("/error/fix_hint")
            .and_then(Value::as_str)
            .is_some_and(|hint| !hint.is_empty()),
        "{PROP}: sequence JPEG refusal must carry a fix hint: {jpeg_seq_err}"
    );
    assert!(
        dir_entries(&jpeg_seq_dir).is_empty(),
        "{PROP}: sequence JPEG refusal wrote files"
    );

    let local_jpeg = home.sb.path("local-ok.jpg");
    let local_jpeg_res = render_frame(
        &home.sb,
        "film",
        &json!({
            "path": path_str(&local_jpeg),
            "frame": 0i32,
            "width": 64u32,
            "height": 48u32,
            "samples": 1u32,
            "engine": "CYCLES",
            "device": "CPU",
            "worker": "home",
            "file_format": "JPEG",
            "attach": "none"
        }),
        PROP,
    );
    assert_eq!(
        local_jpeg_res["file_format"].as_str(),
        Some("JPEG"),
        "{PROP}: local JPEG result: {local_jpeg_res}"
    );
    let jpeg_bytes = fs::read(&local_jpeg).expect("read local JPEG");
    assert!(
        jpeg_bytes.len() >= 3
            && jpeg_bytes[0] == 0xFF
            && jpeg_bytes[1] == 0xD8
            && jpeg_bytes[2] == 0xFF,
        "{PROP}: local JPEG magic"
    );
    let jpeg_stats = read_image(&local_jpeg).expect("decode local JPEG");
    assert_eq!(
        (jpeg_stats.width, jpeg_stats.height),
        (64, 48),
        "{PROP}: local JPEG dimensions"
    );
    assert!(
        jpeg_stats.mean_luma > 0.1,
        "{PROP}: local JPEG is blank (mean_luma={})",
        jpeg_stats.mean_luma
    );

    let final_snapshot = inspect_snapshot(&home.sb, "film");
    assert_eq!(
        final_snapshot, initial,
        "{PROP}: scene settings or active camera changed after renders/refusals"
    );
}

/// P-BB-23d-02: PBT over odd/non-square resolutions above the farm pixel floor,
/// stride/range vs explicit sparse frame lists, samples 1/2, and two workers:
/// exact output file sets, IHDR parity with local, and local pixel parity.
#[test]
fn p_bb_23d_02_pbt_odd_resolution_and_stride_parity() {
    let Some(_) = require_cycles(PROP) else {
        return;
    };
    require_blood(PROP);
    let cluster = make_cluster("t23p02-pbt", 2, None, "film", PROP);
    install_scene(&cluster.home.sb, "film", PROP, PBT_SCENE);
    let home = &cluster.home;
    let baseline = home.sb.path("pbt-baseline.png");
    let baseline_res = render_frame(
        &home.sb,
        "film",
        &json!({
            "path": path_str(&baseline),
            "frame": 0i32,
            "width": 64u32,
            "height": 48u32,
            "samples": 1u32,
            "engine": "CYCLES",
            "device": "CPU",
            "worker": "home",
            "attach": "none"
        }),
        PROP,
    );
    assert_eq!(
        baseline_res["width"].as_u64(),
        Some(64),
        "{PROP}: baseline {baseline_res}"
    );
    check_png(&baseline, 64, 48, PROP);
    let local_header = png_header(&baseline, PROP);
    assert_eq!((local_header.0, local_header.1), (64, 48), "{PROP}: baseline dims");
    assert_eq!(local_header.2, 8, "{PROP}: baseline PNG bit depth");
    assert!(
        matches!(local_header.3, 2 | 6),
        "{PROP}: baseline PNG color type {}",
        local_header.3
    );

    let mut case = 0u32;
    let generator = gens::tuple((
        gens::bool(),
        gens::u8_range(0..=3),
        gens::u8_range(0..=2),
        gens::u8_range(0..=7),
    ));
    bb_property(PROP, 4, generator, |_cx, (explicit, step_i, count_i, variant)| {
        let step = [1i32, 2, 3, 5][usize::from(step_i)];
        let count = [3usize, 5, 7][usize::from(count_i)];
        let (width, height) = [
            (131u32, 127u32),
            (160u32, 105u32),
            (193u32, 89u32),
            (129u32, 129u32),
        ][usize::from(variant % 4)];
        let samples = [1u32, 2][usize::from((variant / 4) % 2)];
        let start = [0i32, 1, 0, 5][usize::from(step_i)];
        let expected: Vec<i32> = (0..count).map(|i| start + (i as i32) * step).collect();
        let out_dir = home.sb.path(format!("pbt-seq-{case}"));
        case += 1;
        let mut params = json!({
            "out_dir": path_str(&out_dir),
            "width": width,
            "height": height,
            "samples": samples,
            "engine": "CYCLES",
            "device": "CPU",
            "detail": true
        });
        if explicit {
            let mut listed = expected.clone();
            listed.push(expected[0]);
            listed.reverse();
            params["frames"] = json!(listed);
        } else {
            let last = expected[expected.len() - 1];
            params["frame_start"] = json!(start);
            params["frame_end"] = json!(last);
            params["frame_step"] = json!(step);
        }
        let (result, job) = run_farm_sequence_case(
            &cluster,
            "film",
            &out_dir,
            &params,
            &expected,
            (width, height),
        );
        assert_eq!(
            result["resolution"],
            json!([width, height, 100]),
            "{PROP}: odd resolution result: {result}"
        );
        assert_eq!(
            result["samples"].as_u64(),
            Some(u64::from(samples)),
            "{PROP}: samples result: {result}"
        );
        assert_eq!(result["engine"].as_str(), Some("CYCLES"), "{PROP}: {result}");
        assert_eq!(result["device"].as_str(), Some("CPU"), "{PROP}: {result}");
        assert!(
            result.get("farm_ineligibility").is_none(),
            "{PROP}: eligible odd-resolution sequence was ineligible: {result}"
        );
        let warnings = result["warnings"].as_array().cloned().unwrap_or_default();
        assert!(
            !warnings.iter().any(|warning| {
                warning
                    .as_str()
                    .is_some_and(|text| text.contains("Rendered locally"))
            }),
            "{PROP}: eligible odd-resolution sequence fell back locally: {result}"
        );
        assert_eq!(
            job["verified"].as_u64(),
            Some(u64::try_from(expected.len()).expect("expected len")),
            "{PROP}: job verification: {job}"
        );
        for &frame in &expected {
            let path = out_dir.join(format!("frame_{frame:04}.png"));
            let stats = check_png(&path, width, height, PROP);
            assert!(
                stats.luma_stddev > 1.0,
                "{PROP}: {} lacks image variance (stddev={})",
                path.display(),
                stats.luma_stddev
            );
            assert_eq!(
                png_header(&path, PROP),
                (width, height, local_header.2, local_header.3),
                "{PROP}: PNG IHDR parity for {}",
                path.display()
            );
        }
        let first_frame = expected[0];
        local_frame_matches(
            &home.sb,
            "film",
            &json!({
                "frame": first_frame,
                "width": width,
                "height": height,
                "samples": samples,
                "engine": "CYCLES",
                "device": "CPU"
            }),
            &out_dir.join(format!("frame_{first_frame:04}.png")),
        );
    })
    .check();
}

/// P-BB-23d-02: cancelling a pinned sequence after committed frames leaves the
/// BARS0001 sidecar; resuming reuses intact committed frames, re-renders a
/// corrupted committed frame and a stale uncommitted path, and removes the
/// sidecar.
#[test]
fn p_bb_23d_02_resume_reuses_intact_and_repairs_corrupt_frame() {
    let Some(real) = require_cycles(PROP) else {
        return;
    };
    require_blood(PROP);
    let slow = SlowCyclesRuntime::new(&real, 0.0, "repair").expect("build slow cycles runtime");
    let cluster = make_cluster("t23p02-repair", 1, Some(slow.bins.clone()), "film", PROP);
    install_scene(&cluster.home.sb, "film", PROP, ANIM_CUBE_BLOOD);
    let home = &cluster.home;
    let w0 = &cluster.workers[0];
    let wid0 = cluster.worker_ids[0].clone();
    set_node_cycles_delay(&home.sb, 0.6);
    set_node_cycles_delay(&w0.sb, 0.6);

    let frames: Vec<i32> = (0..8).collect();
    let out_dir = home.sb.path("repair-out");
    let job_id = submit_bg_sequence(
        &home.sb,
        "film",
        json!({
            "out_dir": path_str(&out_dir),
            "frames": frames,
            "width": 96u32,
            "height": 64u32,
            "samples": 1u32,
            "engine": "CYCLES",
            "device": "CPU",
            "worker": wid0,
            "detail": true,
            "job_name": "repair"
        }),
        PROP,
    );
    wait_until_some(
        Duration::from_secs(30),
        Duration::from_millis(25),
        "at least two verified frames published before cancel",
        || {
            let mut count = 0usize;
            for entry in fs::read_dir(&out_dir).ok()?.flatten() {
                let name = entry.file_name().to_string_lossy().into_owned();
                if name.starts_with("frame_")
                    && name.ends_with(".png")
                    && entry.metadata().ok()?.len() > 0
                {
                    count += 1;
                }
            }
            (count >= 2).then_some(count)
        },
    )
    .unwrap_or_else(|error| {
        panic!(
            "{PROP}: frames did not appear before cancel: {error:#}\n{}",
            home.dump_logs()
        )
    });

    let cancel_result = cancel_job(&home.sb, "film", &job_id, PROP);
    assert_eq!(
        cancel_result["cancelled"].as_bool(),
        Some(true),
        "{PROP}: cancel must be accepted while running: {cancel_result}"
    );
    let terminal = wait_job(&home.sb, "film", &job_id, 30_000, PROP);
    assert_eq!(
        terminal["state"].as_str(),
        Some("cancelled"),
        "{PROP}: cancelled job state: {terminal}"
    );
    assert_eq!(
        terminal["error"]["code"].as_str(),
        Some("JOB_CANCELLED"),
        "{PROP}: cancelled job error: {terminal}"
    );
    let farm_job = wait_farm_job(
        home,
        Duration::from_secs(15),
        "farm job cancelled",
        PROP,
        |job| job["job"] == json!(job_id) && job["stage"] == json!("cancelled"),
    );
    assert!(
        farm_job["verified"].as_u64().unwrap_or(0) >= 2,
        "{PROP}: cancel must preserve verified frames: {farm_job}"
    );
    wait_until_some(
        Duration::from_secs(10),
        Duration::from_millis(25),
        "resume sidecar written after cancel",
        || {
            fs::metadata(out_dir.join(RESUME_SIDECAR))
                .ok()
                .filter(|meta| meta.len() >= 44)
                .map(|_| ())
        },
    )
    .unwrap_or_else(|error| {
        panic!(
            "{PROP}: sidecar missing after cancel: {error:#}\n{}",
            home.dump_logs()
        )
    });

    let entries = dir_entries(&out_dir);
    assert_no_temp(&entries, PROP);
    for name in &entries {
        assert!(
            name == RESUME_SIDECAR
                || (name.starts_with("frame_") && name.ends_with(".png")),
            "{PROP}: unexpected entry after cancel: {name}"
        );
    }
    let mut committed = BTreeSet::new();
    for name in &entries {
        if let Some(stem) = name
            .strip_prefix("frame_")
            .and_then(|rest| rest.strip_suffix(".png"))
            && let Ok(frame) = stem.parse::<i32>()
        {
            committed.insert(frame);
        }
    }
    assert!(
        committed.len() >= 2 && committed.len() < frames.len(),
        "{PROP}: expected a partial commit set, got {committed:?}"
    );
    for &frame in &committed {
        check_png(
            &out_dir.join(format!("frame_{frame:04}.png")),
            96,
            64,
            PROP,
        );
    }
    let sidecar_frames = parse_resume_frames(&out_dir, PROP);
    let sidecar_set: BTreeSet<i32> = sidecar_frames.iter().copied().collect();
    assert_eq!(
        sidecar_set, committed,
        "{PROP}: sidecar frame list must match committed frame files"
    );

    let committed_vec: Vec<i32> = committed.iter().copied().collect();
    let intact_frame = committed_vec[0];
    let corrupt_frame = committed_vec[1];
    let uncommitted_frame = frames
        .iter()
        .copied()
        .find(|frame| !committed.contains(frame))
        .expect("uncommitted frame");
    let intact_path = out_dir.join(format!("frame_{intact_frame:04}.png"));
    let intact_hash = file_sha256(&intact_path).expect("hash intact frame");
    let corrupt_path = out_dir.join(format!("frame_{corrupt_frame:04}.png"));
    fs::write(&corrupt_path, b"garbage").expect("corrupt committed frame");
    let stale_path = out_dir.join(format!("frame_{uncommitted_frame:04}.png"));
    fs::write(&stale_path, b"not a png").expect("write stale uncommitted frame");
    assert!(
        out_dir.join(RESUME_SIDECAR).is_file(),
        "{PROP}: sidecar must still exist before resume"
    );

    set_node_cycles_delay(&home.sb, 0.0);
    set_node_cycles_delay(&w0.sb, 0.0);
    let seen = farm_job_ids(home);
    let resumed = render_sequence(
        &home.sb,
        "film",
        &json!({
            "out_dir": path_str(&out_dir),
            "frames": frames,
            "width": 96u32,
            "height": 64u32,
            "samples": 1u32,
            "engine": "CYCLES",
            "device": "CPU",
            "worker": wid0,
            "detail": true
        }),
        PROP,
    );
    assert_eq!(
        resumed["frames_rendered"].as_u64(),
        Some(frames.len() as u64),
        "{PROP}: resumed frames_rendered: {resumed}"
    );
    assert_eq!(
        resumed["frame_count"].as_u64(),
        Some(frames.len() as u64),
        "{PROP}: resumed frame_count: {resumed}"
    );
    let rows = resumed["frames"].as_array().expect("resumed detail rows");
    for (row, frame) in rows.iter().zip(&frames) {
        assert_eq!(
            row["frame"].as_i64(),
            Some(i64::from(*frame)),
            "{PROP}: resumed row order: {rows:?}"
        );
    }
    let resumed_job = wait_new_complete_job(home, "film", &seen, Duration::from_secs(30), PROP);
    let expected_total = frames.len() as u64 - (committed.len() as u64 - 1);
    assert_pinned_lane(&resumed_job, &wid0, expected_total, PROP);
    assert_eq!(
        resumed_job["total"].as_u64(),
        Some(expected_total),
        "{PROP}: resume must re-render only the corrupt and missing frames: {resumed_job}"
    );

    assert_files(&out_dir, &frame_names(&frames, "png"), PROP);
    for frame in &frames {
        check_png(
            &out_dir.join(format!("frame_{frame:04}.png")),
            96,
            64,
            PROP,
        );
    }
    assert_eq!(
        file_sha256(&intact_path).expect("rehash intact frame"),
        intact_hash,
        "{PROP}: resume rewrote intact committed frame {intact_frame}"
    );
    check_png(&corrupt_path, 96, 64, PROP);
    check_png(&stale_path, 96, 64, PROP);
    assert_distinct_frames(&out_dir, &frames, PROP);
    local_frame_matches(
        &home.sb,
        "film",
        &json!({
            "frame": corrupt_frame,
            "width": 96u32,
            "height": 64u32,
            "samples": 1u32,
            "engine": "CYCLES",
            "device": "CPU"
        }),
        &corrupt_path,
    );
}
