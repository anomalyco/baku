//! T23-deep p01: multi-worker frame distribution, streaming commits, and parity.
//!
//! Drives real `ba`/`ba-daemon` farm clusters over loopback only. Zero internal
//! Baku crate imports, zero transport-internal assertions, zero blocking sleep
//! calls, and zero platform-specific process-table reads so every test runs
//! identically on macOS and Linux.

use crate::farm_deep_common::*;
use ba_tear_bb::oracles::{ImageStats, file_sha256, image_diff, read_image};
use ba_tear_bb::{
    FarmCluster, FarmNode, Sandbox, bb_property, require_blood, require_cycles, wait_until_some,
};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::Duration;
use tear_pbt::prelude::*;

const PROP: &str = "P-BB-23d-01";

const SCENE_SCRIPT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    s.sky(0.08, 0.12, 0.18)?
    let mat = s.material("Mat", baku.pbr(0.8, 0.25, 0.2, 0.1, 0.4))?
    let b = s.box("Cube", 1.2, 1.2, 1.2)?.at(0.0, 0.0, 0.6)?.mat(mat)?
    let _ = b.key_loc(0u32, -0.8, 0.0, 0.6)?
    let _ = b.key_loc(20u32, 1.4, 0.0, 0.6)?
    let _ = s.light(baku.point(500.0, 0.1).at(2.0, -2.0, 3.0))?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "Cam",
        camera: baku.camera(42.0).at(0.0, -4.5, 1.8).look_at(0.0, 0.0, 0.6),
    })?
}
"#;

const MUTATED_SCENE_SCRIPT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    s.sky(0.16, 0.05, 0.02)?
    let mat = s.material("Mat", baku.pbr(0.15, 0.75, 0.3, 0.05, 0.5))?
    let b = s.box("Cube", 1.2, 1.2, 1.2)?.at(0.0, 0.0, 0.6)?.mat(mat)?
    let _ = b.key_loc(0u32, -0.8, 0.0, 0.6)?
    let _ = b.key_loc(20u32, 1.4, 0.0, 0.6)?
    let _ = s.light(baku.point(650.0, 0.15).at(2.0, -2.0, 3.0))?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "Cam",
        camera: baku.camera(42.0).at(0.0, -4.5, 1.8).look_at(0.0, 0.0, 0.6),
    })?
}
"#;

fn render_local_frames(
    sb: &Sandbox,
    session: &str,
    out_dir: &Path,
    frames: &[i32],
    prop: &str,
) -> Value {
    let out = sb
        .ba_json(
            session,
            "render.sequence",
            &json!({
                "out_dir": path_str(out_dir),
                "frames": frames,
                "width": 128u32,
                "height": 128u32,
                "samples": 1u32,
                "engine": "CYCLES",
                "device": "CPU",
                "worker": "home"
            }),
        )
        .unwrap_or_else(|error| panic!("{prop}: single-node render.sequence: {error:#}"));
    let result = ok_json(&out, prop);
    assert_eq!(
        result["frames_rendered"].as_u64(),
        Some(frames.len() as u64),
        "{prop}: single-node frames_rendered: {result}"
    );
    result
}

fn submit_and_wait_sequence(
    sb: &Sandbox,
    out_dir: &Path,
    frames: &[i32],
    worker: Option<&str>,
    job_name: &str,
    prop: &str,
) -> (String, Value) {
    let mut params = json!({
        "out_dir": path_str(out_dir),
        "frames": frames,
        "width": 128u32,
        "height": 128u32,
        "samples": 1u32,
        "engine": "CYCLES",
        "device": "CPU",
        "job_name": job_name
    });
    if let Some(worker) = worker {
        params["worker"] = json!(worker);
    }
    let job_id = submit_bg_sequence(sb, "film", params, prop);
    let waited = wait_job(sb, "film", &job_id, 60_000, prop);
    assert_eq!(
        waited["state"].as_str(),
        Some("succeeded"),
        "{prop}: background job {job_name} did not succeed: {waited}"
    );
    let result = waited["result"].clone();
    assert_eq!(
        result["frames_rendered"].as_u64(),
        Some(frames.len() as u64),
        "{prop}: frames_rendered for {job_name}: {result}"
    );
    (job_id, result)
}

fn wait_complete_by_id(
    home: &FarmNode,
    job_id: &str,
    total: u64,
    desc: &str,
    prop: &str,
) -> Value {
    wait_farm_job(home, Duration::from_secs(55), desc, prop, |job| {
        job["job"].as_str() == Some(job_id)
            && job["session"].as_str() == Some("film")
            && job["stage"].as_str() == Some("complete")
            && job["verified"].as_u64() == Some(total)
    })
}

fn lane_breakdown(job: &Value, total: u64, prop: &str) -> (u64, BTreeMap<String, u64>) {
    let home_frames = job["home_frames"]
        .as_u64()
        .unwrap_or_else(|| panic!("{prop}: missing home_frames: {job}"));
    let lanes = job["lanes"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: missing lanes: {job}"));
    let mut map = BTreeMap::new();
    let mut sum = 0u64;
    for lane in lanes {
        let id = lane["id"]
            .as_str()
            .unwrap_or_else(|| panic!("{prop}: lane missing id: {job}"))
            .to_owned();
        let verified = lane["verified"]
            .as_u64()
            .unwrap_or_else(|| panic!("{prop}: lane missing verified: {job}"));
        assert!(is_lower_hex(&id, 64), "{prop}: lane id must be 64-hex: {job}");
        sum += verified;
        map.insert(id, verified);
    }
    assert_eq!(
        home_frames + sum,
        total,
        "{prop}: home_frames + lanes must partition {total}: {job}"
    );
    (home_frames, map)
}

fn assert_unique_frame_pngs(
    out_dir: &Path,
    frames: &[i32],
    width: u32,
    height: u32,
    prop: &str,
) -> BTreeSet<String> {
    let mut hashes = BTreeSet::new();
    for &frame in frames {
        let path = out_dir.join(format!("frame_{frame:04}.png"));
        check_png(&path, width, height, prop);
        let hash = file_sha256(&path)
            .unwrap_or_else(|error| panic!("{prop}: hash {}: {error:#}", path.display()));
        assert_eq!(hash.len(), 64, "{prop}: bad sha256 length for {frame}");
        assert!(
            hashes.insert(hash),
            "{prop}: duplicate pixels/hash for frame {frame} in {}",
            out_dir.display()
        );
    }
    hashes
}

fn assert_frames_parity(
    out_dir: &Path,
    oracle_dir: &Path,
    frames: &[i32],
    max_mae: f64,
    prop: &str,
) {
    for &frame in frames {
        let name = format!("frame_{frame:04}.png");
        let actual = check_png(&out_dir.join(&name), 128, 128, prop);
        let oracle = check_png(&oracle_dir.join(&name), 128, 128, prop);
        assert_parity(&actual, &oracle, max_mae, prop);
    }
}

fn assert_png_parity(actual: &Path, oracle: &Path, max_mae: f64, prop: &str) {
    let actual_stats = check_png(actual, 128, 128, prop);
    let oracle_stats = check_png(oracle, 128, 128, prop);
    assert_parity(&actual_stats, &oracle_stats, max_mae, prop);
}

fn assert_frames_differ(a: &Path, b: &Path, prop: &str) {
    let a_stats = read_image(a)
        .unwrap_or_else(|error| panic!("{prop}: decode {}: {error:#}", a.display()));
    let b_stats = read_image(b)
        .unwrap_or_else(|error| panic!("{prop}: decode {}: {error:#}", b.display()));
    let diff = image_diff(&a_stats, &b_stats)
        .unwrap_or_else(|error| panic!("{prop}: image_diff: {error:#}"));
    assert!(
        diff.changed_frac > 0.01 || diff.mae > 1.0,
        "{prop}: {} and {} must differ (mae={}, max_err={}, changed_frac={})",
        a.display(),
        b.display(),
        diff.mae,
        diff.max_err,
        diff.changed_frac
    );
}

fn assert_provenance(job: &Value, out_dir: &Path, frames: &[i32], prop: &str) {
    let provenance = job["provenance"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: missing provenance: {job}"));
    assert_eq!(
        provenance.len(),
        frames.len(),
        "{prop}: provenance row count: {job}"
    );
    let mut seen = BTreeSet::new();
    for row in provenance {
        let frame = i32::try_from(
            row["frame"]
                .as_i64()
                .unwrap_or_else(|| panic!("{prop}: provenance missing frame: {row}")),
        )
        .expect("provenance frame fits i32");
        assert!(
            frames.contains(&frame),
            "{prop}: unexpected provenance frame {frame}: {row}"
        );
        assert!(
            seen.insert(frame),
            "{prop}: duplicate provenance frame {frame}: {job}"
        );
        let path = out_dir.join(format!("frame_{frame:04}.png"));
        let actual = file_sha256(&path)
            .unwrap_or_else(|error| panic!("{prop}: hash {}: {error:#}", path.display()));
        assert_eq!(
            row["sha256"].as_str(),
            Some(actual.as_str()),
            "{prop}: provenance sha256 mismatch for frame {frame}: {row}"
        );
        assert_eq!(
            row["cycles"].as_str(),
            Some("CPU"),
            "{prop}: provenance cycles for frame {frame}: {row}"
        );
        assert!(
            row["received_ms"].as_u64().is_some_and(|ms| ms > 0),
            "{prop}: provenance received_ms for frame {frame}: {row}"
        );
    }
    let expected: BTreeSet<i32> = frames.iter().copied().collect();
    assert_eq!(
        seen, expected,
        "{prop}: provenance frames must cover requested set: {job}"
    );
}

/// P-BB-23d-01 (1): three paired workers plus Home render a 12-frame sequence
/// with measurable per-frame cycles delay. Streaming commits are observed in the
/// output directory while the job is still rendering and frames remain missing;
/// all three remote lanes verify frames, the partition is exact-once, committed
/// bytes never change after publication, and pixels match a single-node render.
#[test]
fn p_bb_23d_01_three_worker_distribution_streaming_and_exact_once() {
    let Some(real) = require_cycles(PROP) else {
        return;
    };
    require_blood(PROP);
    let _slow = SlowCyclesRuntime::new(&real, 0.0, "stream").expect("create cycles wrapper");
    let cluster = FarmCluster::with_config(
        "t23d-stream",
        3,
        json!({"loopback": true, "device": "CPU"}),
        Some(_slow.bins.clone()),
    )
    .expect("create 3-worker cluster");
    cluster
        .pair_all("film", Duration::from_secs(90))
        .unwrap_or_else(|error| {
            panic!(
                "{PROP}: pair workers: {error:#}\n{}",
                cluster.home.dump_logs()
            )
        });
    set_node_cycles_delay(&cluster.home.sb, 0.45);
    for worker in &cluster.workers {
        set_node_cycles_delay(&worker.sb, 0.45);
    }
    install_scene(&cluster.home.sb, "film", PROP, SCENE_SCRIPT);

    let frames: Vec<i32> = (0..12).collect();
    let out_dir = cluster.home.sb.path("stream-out");
    let job_id = submit_bg_sequence(
        &cluster.home.sb,
        "film",
        json!({
            "out_dir": path_str(&out_dir),
            "frames": frames,
            "width": 128u32,
            "height": 128u32,
            "samples": 1u32,
            "engine": "CYCLES",
            "device": "CPU",
            "detail": true,
            "job_name": "stream-12"
        }),
        PROP,
    );

    let (early, early_verified) = wait_until_some(
        Duration::from_secs(30),
        Duration::from_millis(25),
        "streaming PNG visible while farm job still rendering",
        || {
            let status = cluster.home.status().ok()?;
            let job = farm_job(&status, &job_id)?;
            if job["stage"].as_str() != Some("render") {
                return None;
            }
            let verified = job["verified"].as_u64()?;
            if verified >= 12 {
                return None;
            }
            let mut found = Vec::new();
            for name in dir_entries(&out_dir) {
                if name.starts_with('.') || !name.ends_with(".png") {
                    continue;
                }
                let path = out_dir.join(&name);
                let Ok(stats) = read_image(&path) else {
                    continue;
                };
                if stats.width != 128
                    || stats.height != 128
                    || stats.mean_luma <= 0.1
                    || stats.luma_stddev <= 0.5
                {
                    continue;
                }
                let Ok(hash) = file_sha256(&path) else {
                    continue;
                };
                found.push((name, hash));
            }
            found.sort();
            if found.is_empty() {
                return None;
            }
            Some((found, verified))
        },
    )
    .unwrap_or_else(|error| {
        panic!(
            "{PROP}: did not observe a streamed frame while rendering: {error:#}\n{}",
            cluster.home.dump_logs()
        )
    });
    assert!(
        early_verified < 12,
        "{PROP}: streamed observation must happen before completion"
    );
    assert!(!early.is_empty(), "{PROP}: no early streamed frames");
    assert!(early.len() <= 12, "{PROP}: too many early frames: {early:?}");
    let early_names: BTreeSet<&str> = early.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(
        early_names.len(),
        early.len(),
        "{PROP}: duplicate early frame names: {early:?}"
    );

    let waited = wait_job(&cluster.home.sb, "film", &job_id, 60_000, PROP);
    assert_eq!(
        waited["state"].as_str(),
        Some("succeeded"),
        "{PROP}: streamed job did not succeed: {waited}"
    );
    let result = waited["result"].clone();
    assert_eq!(
        result["frames_rendered"].as_u64(),
        Some(12),
        "{PROP}: {result}"
    );
    assert_eq!(result["frame_count"].as_u64(), Some(12), "{PROP}: {result}");
    assert_eq!(result["engine"].as_str(), Some("CYCLES"), "{PROP}: {result}");
    assert_eq!(result["device"].as_str(), Some("CPU"), "{PROP}: {result}");
    let rows = result["frames"]
        .as_array()
        .unwrap_or_else(|| panic!("{PROP}: missing frames rows: {result}"));
    assert_eq!(rows.len(), 12, "{PROP}: {result}");
    for (row, frame) in rows.iter().zip(0..12i32) {
        assert_eq!(
            row["frame"].as_i64(),
            Some(i64::from(frame)),
            "{PROP}: frame rows must be sorted request order: {rows:?}"
        );
    }
    let chunks = result["chunks"]
        .as_array()
        .unwrap_or_else(|| panic!("{PROP}: missing chunks: {result}"));
    assert!(!chunks.is_empty(), "{PROP}: empty chunks: {result}");
    let mut ranges = Vec::new();
    let mut chunk_sum = 0u64;
    for chunk in chunks {
        let start = chunk["frame_start"]
            .as_i64()
            .unwrap_or_else(|| panic!("{PROP}: chunk missing frame_start: {chunk}"));
        let end = chunk["frame_end"]
            .as_i64()
            .unwrap_or_else(|| panic!("{PROP}: chunk missing frame_end: {chunk}"));
        let count = chunk["frame_count"]
            .as_u64()
            .unwrap_or_else(|| panic!("{PROP}: chunk missing frame_count: {chunk}"));
        assert!(
            start <= end && start >= 0 && end < 12,
            "{PROP}: bad chunk range {start}..={end}: {result}"
        );
        assert_eq!(
            count,
            u64::try_from(end - start + 1).expect("positive chunk span"),
            "{PROP}: chunk frame_count mismatch: {chunk}"
        );
        chunk_sum += count;
        ranges.push((start, end));
    }
    assert_eq!(chunk_sum, 12, "{PROP}: chunks must cover 12 frames: {result}");
    ranges.sort_unstable();
    for pair in ranges.windows(2) {
        assert!(
            pair[0].1 < pair[1].0,
            "{PROP}: chunks overlap: {ranges:?}"
        );
    }

    let job = wait_complete_by_id(&cluster.home, &job_id, 12, "streamed farm job", PROP);
    set_node_cycles_delay(&cluster.home.sb, 0.0);
    for worker in &cluster.workers {
        set_node_cycles_delay(&worker.sb, 0.0);
    }
    assert_files(&out_dir, &frame_names(&frames, "png"), PROP);
    assert_unique_frame_pngs(&out_dir, &frames, 128, 128, PROP);
    for (name, hash) in &early {
        let final_hash = file_sha256(&out_dir.join(name))
            .unwrap_or_else(|error| panic!("{PROP}: hash streamed {name}: {error:#}"));
        assert_eq!(
            &final_hash, hash,
            "{PROP}: streamed frame {name} bytes changed after publication"
        );
    }

    let (home_frames, lanes) = lane_breakdown(&job, 12, PROP);
    assert_eq!(
        lanes.len(),
        3,
        "{PROP}: all three remote workers must verify frames: {job}"
    );
    for wid in &cluster.worker_ids {
        assert!(
            lanes.get(wid).is_some_and(|&verified| verified > 0),
            "{PROP}: worker {wid} verified no frames: {job}"
        );
    }
    for id in lanes.keys() {
        assert!(
            cluster.worker_ids.contains(id),
            "{PROP}: unexpected lane id {id}: {job}"
        );
    }
    assert!(
        home_frames < 12,
        "{PROP}: distributed job must not run entirely on home: {job}"
    );
    assert_eq!(job["retries"].as_u64(), Some(0), "{PROP}: retries: {job}");
    assert_eq!(
        job["stale_rejections"].as_u64(),
        Some(0),
        "{PROP}: stale_rejections: {job}"
    );
    assert_eq!(
        job["skip_home"].as_bool(),
        Some(false),
        "{PROP}: skip_home: {job}"
    );
    assert_eq!(
        job["cycles"].as_str(),
        Some("CPU"),
        "{PROP}: cycles: {job}"
    );
    assert_provenance(&job, &out_dir, &frames, PROP);
    if let Some(calibration) = job["calibration"].as_array() {
        for row in calibration {
            assert_eq!(
                row["accepted"].as_bool(),
                Some(true),
                "{PROP}: calibration row rejected: {row}"
            );
            assert!(
                row["mae_milli"].as_u64().is_some_and(|value| value <= 2000),
                "{PROP}: calibration mae_milli: {row}"
            );
            assert!(
                row["p99_99"].as_u64().is_some_and(|value| value <= 32),
                "{PROP}: calibration p99_99: {row}"
            );
        }
    }

    let local_dir = cluster.home.sb.path("single-node-out");
    render_local_frames(&cluster.home.sb, "film", &local_dir, &frames, PROP);
    assert_files(&local_dir, &frame_names(&frames, "png"), PROP);
    assert_frames_parity(&out_dir, &local_dir, &frames, 2.0, PROP);
}

/// P-BB-23d-01 (2): warm-session / warm-worker regression for repeated frame-1
/// renders. A cold local reference anchors frames 0, 1, 2 and 5; the warm
/// session renders a first sequence, seeks to frame 5 via render.frame, renders
/// pinned and unpinned sequences on the same warm workers, then swaps in a
/// mutated scene and renders again. Frames 0 and 1 always match the fresh cold
/// reference and never stay stuck at frame 5 or the previous scene.
#[test]
fn p_bb_23d_01_warm_session_frame_one_and_repeat_sequence_parity() {
    let Some(_) = require_cycles(PROP) else {
        return;
    };
    require_blood(PROP);
    let oracle_sb = Sandbox::new("t23d-warm-oracle").expect("cold oracle sandbox");
    install_scene(&oracle_sb, "oracle", PROP, SCENE_SCRIPT);
    let oracle_frames = [0i32, 1, 2, 5];
    let oracle_dir = oracle_sb.path("frames");
    render_local_frames(&oracle_sb, "oracle", &oracle_dir, &oracle_frames, PROP);
    assert_files(&oracle_dir, &frame_names(&oracle_frames, "png"), PROP);
    assert_unique_frame_pngs(&oracle_dir, &oracle_frames, 128, 128, PROP);

    let mutated_sb = Sandbox::new("t23d-warm-oracle-mutated").expect("mutated oracle sandbox");
    install_scene(&mutated_sb, "oracle-mut", PROP, MUTATED_SCENE_SCRIPT);
    let mutated_frames = [0i32, 1, 2];
    let mutated_dir = mutated_sb.path("frames");
    render_local_frames(
        &mutated_sb,
        "oracle-mut",
        &mutated_dir,
        &mutated_frames,
        PROP,
    );
    assert_files(&mutated_dir, &frame_names(&mutated_frames, "png"), PROP);
    assert_unique_frame_pngs(&mutated_dir, &mutated_frames, 128, 128, PROP);

    let cluster = FarmCluster::new("t23d-warm", 2).expect("create warm cluster");
    cluster
        .pair_all("film", Duration::from_secs(90))
        .unwrap_or_else(|error| {
            panic!(
                "{PROP}: pair warm workers: {error:#}\n{}",
                cluster.home.dump_logs()
            )
        });
    install_scene(&cluster.home.sb, "film", PROP, SCENE_SCRIPT);
    let wid0 = cluster.worker_ids[0].clone();

    // Sequence 1: unpinned distributed render on the warm session.
    let out1 = cluster.home.sb.path("warm-seq1");
    let (job_id1, res1) = submit_and_wait_sequence(
        &cluster.home.sb,
        &out1,
        &oracle_frames,
        None,
        "warm-seq1",
        PROP,
    );
    assert_eq!(res1["frame_count"].as_u64(), Some(4), "{PROP}: {res1}");
    let job1 = wait_complete_by_id(&cluster.home, &job_id1, 4, "warm seq1 farm job", PROP);
    let (home1, lanes1) = lane_breakdown(&job1, 4, PROP);
    assert!(home1 < 4, "{PROP}: seq1 must distribute: {job1}");
    assert!(!lanes1.is_empty(), "{PROP}: seq1 had no remote lanes: {job1}");
    for id in lanes1.keys() {
        assert!(
            cluster.worker_ids.contains(id),
            "{PROP}: unexpected lane id {id}: {job1}"
        );
    }
    assert_files(&out1, &frame_names(&oracle_frames, "png"), PROP);
    assert_unique_frame_pngs(&out1, &oracle_frames, 128, 128, PROP);
    assert_frames_parity(&out1, &oracle_dir, &oracle_frames, 1.0, PROP);
    assert_frames_differ(
        &out1.join("frame_0000.png"),
        &out1.join("frame_0005.png"),
        PROP,
    );
    let session_id = cluster
        .home
        .sb
        .session_record("film")
        .unwrap_or_else(|| panic!("{PROP}: missing warm session record"))
        .session_id;

    // Seek to frame 5 on the same session.
    let seek_path = cluster.home.sb.path("seek-5.png");
    let seek_out = cluster
        .home
        .sb
        .ba_json(
            "film",
            "render.frame",
            &json!({
                "path": path_str(&seek_path),
                "frame": 5,
                "width": 128u32,
                "height": 128u32,
                "samples": 1u32,
                "engine": "CYCLES",
                "device": "CPU",
                "worker": "home",
                "attach": "none"
            }),
        )
        .expect("seek render.frame");
    let seek = ok_json(&seek_out, PROP);
    assert_eq!(seek["frame"].as_i64(), Some(5), "{PROP}: {seek}");
    assert_eq!(seek["width"].as_u64(), Some(128), "{PROP}: {seek}");
    assert_eq!(seek["height"].as_u64(), Some(128), "{PROP}: {seek}");
    check_png(&seek_path, 128, 128, PROP);
    assert_png_parity(
        &seek_path,
        &oracle_dir.join("frame_0005.png"),
        1.0,
        PROP,
    );

    // Sequence 2: pinned to the first warm worker.
    let out2 = cluster.home.sb.path("warm-seq2-pinned");
    let seq2_frames = [1i32, 2];
    let (job_id2, res2) = submit_and_wait_sequence(
        &cluster.home.sb,
        &out2,
        &seq2_frames,
        Some(&wid0),
        "warm-seq2-pinned",
        PROP,
    );
    assert_eq!(res2["frame_count"].as_u64(), Some(2), "{PROP}: {res2}");
    let job2 = wait_complete_by_id(&cluster.home, &job_id2, 2, "warm seq2 pinned job", PROP);
    let (home2, lanes2) = lane_breakdown(&job2, 2, PROP);
    assert_eq!(
        home2, 0,
        "{PROP}: pinned sequence must not run on home: {job2}"
    );
    assert_eq!(
        lanes2.get(&wid0).copied(),
        Some(2),
        "{PROP}: pinned warm worker must verify both frames: {job2}"
    );
    for id in lanes2.keys() {
        assert!(
            cluster.worker_ids.contains(id),
            "{PROP}: unexpected lane id {id}: {job2}"
        );
    }
    assert_files(&out2, &frame_names(&seq2_frames, "png"), PROP);
    assert_unique_frame_pngs(&out2, &seq2_frames, 128, 128, PROP);
    assert_frames_parity(&out2, &oracle_dir, &seq2_frames, 1.0, PROP);
    assert_frames_differ(
        &out2.join("frame_0001.png"),
        &oracle_dir.join("frame_0005.png"),
        PROP,
    );

    // Sequence 3: unpinned again, must keep frames 0 and 1 fresh.
    let out3 = cluster.home.sb.path("warm-seq3");
    let seq3_frames = [0i32, 1, 5];
    let (job_id3, res3) = submit_and_wait_sequence(
        &cluster.home.sb,
        &out3,
        &seq3_frames,
        None,
        "warm-seq3",
        PROP,
    );
    assert_eq!(res3["frame_count"].as_u64(), Some(3), "{PROP}: {res3}");
    let job3 = wait_complete_by_id(&cluster.home, &job_id3, 3, "warm seq3 job", PROP);
    let (home3, lanes3) = lane_breakdown(&job3, 3, PROP);
    assert!(home3 < 3, "{PROP}: seq3 must distribute: {job3}");
    assert!(!lanes3.is_empty(), "{PROP}: seq3 had no remote lanes: {job3}");
    for id in lanes3.keys() {
        assert!(
            cluster.worker_ids.contains(id),
            "{PROP}: unexpected lane id {id}: {job3}"
        );
    }
    assert_files(&out3, &frame_names(&seq3_frames, "png"), PROP);
    assert_unique_frame_pngs(&out3, &seq3_frames, 128, 128, PROP);
    assert_frames_parity(&out3, &oracle_dir, &seq3_frames, 1.0, PROP);
    assert_frames_differ(
        &out3.join("frame_0000.png"),
        &oracle_dir.join("frame_0005.png"),
        PROP,
    );
    assert_frames_differ(
        &out3.join("frame_0001.png"),
        &oracle_dir.join("frame_0005.png"),
        PROP,
    );

    // Mutate the scene in the same session and verify frames 0/1 are freshly rendered.
    cluster
        .home
        .sb
        .run_blood("film", MUTATED_SCENE_SCRIPT, &["--reset", "--no-qa"])
        .expect("run mutated scene with --reset")
        .assert_ok(PROP);
    let out4 = cluster.home.sb.path("warm-mutated");
    let (job_id4, res4) = submit_and_wait_sequence(
        &cluster.home.sb,
        &out4,
        &mutated_frames,
        None,
        "warm-mutated",
        PROP,
    );
    assert_eq!(res4["frame_count"].as_u64(), Some(3), "{PROP}: {res4}");
    let job4 = wait_complete_by_id(&cluster.home, &job_id4, 3, "warm mutated job", PROP);
    let (home4, lanes4) = lane_breakdown(&job4, 3, PROP);
    assert!(home4 < 3, "{PROP}: mutated seq must distribute: {job4}");
    assert!(
        !lanes4.is_empty(),
        "{PROP}: mutated seq had no remote lanes: {job4}"
    );
    for id in lanes4.keys() {
        assert!(
            cluster.worker_ids.contains(id),
            "{PROP}: unexpected lane id {id}: {job4}"
        );
    }
    assert_files(&out4, &frame_names(&mutated_frames, "png"), PROP);
    assert_unique_frame_pngs(&out4, &mutated_frames, 128, 128, PROP);
    assert_frames_parity(&out4, &mutated_dir, &mutated_frames, 1.0, PROP);
    for frame in [0i32, 1] {
        let name = format!("frame_{frame:04}.png");
        assert_frames_differ(&out4.join(&name), &oracle_dir.join(&name), PROP);
    }
    assert_frames_differ(
        &out4.join("frame_0000.png"),
        &out4.join("frame_0002.png"),
        PROP,
    );
    assert_eq!(
        cluster.home.sb.session_record("film").map(|r| r.session_id),
        Some(session_id),
        "{PROP}: warm session id changed across repeat renders"
    );
}

/// P-BB-23d-01 (3): heterogeneous workers adapt to a slow peer. With one worker
/// throttled to 1.5s per frame, one fast worker at 0.05s and home at 0.8s across
/// 16 frames, the fast worker verifies strictly more frames than the slow one,
/// the partition sums cleanly, all frames are valid/distinct, and both workers
/// return to idle.
#[test]
fn p_bb_23d_01_heterogeneous_slow_worker_adaptive_work_stealing() {
    let Some(real) = require_cycles(PROP) else {
        return;
    };
    require_blood(PROP);
    let _slow = SlowCyclesRuntime::new(&real, 0.0, "hetero").expect("create cycles wrapper");
    let cluster = FarmCluster::with_config(
        "t23d-hetero",
        2,
        json!({"loopback": true, "device": "CPU"}),
        Some(_slow.bins.clone()),
    )
    .expect("create heterogeneous cluster");
    cluster
        .pair_all("film", Duration::from_secs(90))
        .unwrap_or_else(|error| {
            panic!(
                "{PROP}: pair heterogeneous workers: {error:#}\n{}",
                cluster.home.dump_logs()
            )
        });
    set_node_cycles_delay(&cluster.workers[0].sb, 1.5);
    set_node_cycles_delay(&cluster.workers[1].sb, 0.05);
    set_node_cycles_delay(&cluster.home.sb, 0.8);
    install_scene(&cluster.home.sb, "film", PROP, SCENE_SCRIPT);

    let frames: Vec<i32> = (0..16).collect();
    let out_dir = cluster.home.sb.path("hetero-out");
    let (job_id, result) = submit_and_wait_sequence(
        &cluster.home.sb,
        &out_dir,
        &frames,
        None,
        "hetero-16",
        PROP,
    );
    assert_eq!(result["frame_count"].as_u64(), Some(16), "{PROP}: {result}");
    let job = wait_complete_by_id(&cluster.home, &job_id, 16, "heterogeneous job", PROP);
    set_node_cycles_delay(&cluster.home.sb, 0.0);
    set_node_cycles_delay(&cluster.workers[0].sb, 0.0);
    set_node_cycles_delay(&cluster.workers[1].sb, 0.0);

    let (_home_frames, lanes) = lane_breakdown(&job, 16, PROP);
    for id in lanes.keys() {
        assert!(
            cluster.worker_ids.contains(id),
            "{PROP}: unexpected lane id {id}: {job}"
        );
    }
    let slow_wid = cluster.worker_ids[0].clone();
    let fast_wid = cluster.worker_ids[1].clone();
    let slow_verified = lanes.get(&slow_wid).copied().unwrap_or(0);
    let fast_verified = lanes.get(&fast_wid).copied().unwrap_or(0);
    assert!(
        fast_verified > slow_verified,
        "{PROP}: fast worker {fast_wid} verified {fast_verified}, must exceed slow worker {slow_wid} verified {slow_verified}: {job}"
    );
    assert_eq!(job["retries"].as_u64(), Some(0), "{PROP}: retries: {job}");
    assert_eq!(
        job["stale_rejections"].as_u64(),
        Some(0),
        "{PROP}: stale_rejections: {job}"
    );
    assert_files(&out_dir, &frame_names(&frames, "png"), PROP);
    assert_unique_frame_pngs(&out_dir, &frames, 128, 128, PROP);
    wait_worker_idle(&cluster.home, &slow_wid, Duration::from_secs(30), PROP);
    wait_worker_idle(&cluster.home, &fast_wid, Duration::from_secs(30), PROP);
}

/// P-BB-23d-01 (4): a worker yielded by a local foreground lock is excluded
/// from an unpinned distributed sequence while its ready peer and home finish
/// every frame. Releasing the lock returns the worker to idle and a pinned
/// frame then runs exclusively on that recovered worker.
#[test]
fn p_bb_23d_01_yielded_worker_excluded_from_unpinned_sequence_then_recovers() {
    let Some(_) = require_cycles(PROP) else {
        return;
    };
    require_blood(PROP);
    let cluster = FarmCluster::new("t23d-yield", 2).expect("create yield cluster");
    cluster
        .pair_all("film", Duration::from_secs(90))
        .unwrap_or_else(|error| {
            panic!(
                "{PROP}: pair yield workers: {error:#}\n{}",
                cluster.home.dump_logs()
            )
        });
    install_scene(&cluster.home.sb, "film", PROP, SCENE_SCRIPT);
    let wid0 = cluster.worker_ids[0].clone();
    let wid1 = cluster.worker_ids[1].clone();

    let lock = cluster.workers[0]
        .hold_foreground_lock()
        .expect("hold worker0 foreground lock");
    wait_worker_state(
        &cluster.home,
        &wid0,
        Duration::from_secs(15),
        "worker yielded with local_priority",
        PROP,
        |worker| {
            worker.is_some_and(|row| {
                row["state"].as_str() == Some("yielded")
                    && row["reason"].as_str() == Some("local_priority")
                    && row["cycles"].as_str() == Some("CPU")
            })
        },
    );

    let frames: Vec<i32> = (0..8).collect();
    let out_dir = cluster.home.sb.path("yield-unpinned");
    let (job_id, result) = submit_and_wait_sequence(
        &cluster.home.sb,
        &out_dir,
        &frames,
        None,
        "yield-unpinned-8",
        PROP,
    );
    assert_eq!(result["frame_count"].as_u64(), Some(8), "{PROP}: {result}");
    let job = wait_complete_by_id(
        &cluster.home,
        &job_id,
        8,
        "unpinned job while worker0 yielded",
        PROP,
    );
    let (home_frames, lanes) = lane_breakdown(&job, 8, PROP);
    for id in lanes.keys() {
        assert!(
            cluster.worker_ids.contains(id),
            "{PROP}: unexpected lane id {id}: {job}"
        );
    }
    assert_eq!(
        lanes.get(&wid0).copied().unwrap_or(0),
        0,
        "{PROP}: yielded worker {wid0} must verify zero frames: {job}"
    );
    let w1_verified = lanes.get(&wid1).copied().unwrap_or(0);
    assert!(
        w1_verified > 0,
        "{PROP}: ready worker {wid1} verified no frames while peer yielded: {job}"
    );
    assert!(
        home_frames > 0 && home_frames < 8,
        "{PROP}: home must share the sequence with ready worker: {job}"
    );
    assert_files(&out_dir, &frame_names(&frames, "png"), PROP);
    assert_unique_frame_pngs(&out_dir, &frames, 128, 128, PROP);

    drop(lock);
    wait_worker_idle(&cluster.home, &wid0, Duration::from_secs(20), PROP);

    let pinned_path = cluster.home.sb.path("recovered-pinned.png");
    let pinned_out = cluster
        .home
        .sb
        .ba_json(
            "film",
            "render.frame",
            &json!({
                "path": path_str(&pinned_path),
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
        .expect("pinned render.frame after foreground release");
    let pinned = ok_json(&pinned_out, PROP);
    assert_eq!(pinned["frame"].as_i64(), Some(2), "{PROP}: {pinned}");
    assert_eq!(pinned["width"].as_u64(), Some(64), "{PROP}: {pinned}");
    assert_eq!(pinned["height"].as_u64(), Some(48), "{PROP}: {pinned}");
    check_png(&pinned_path, 64, 48, PROP);
    wait_farm_job(
        &cluster.home,
        Duration::from_secs(20),
        "pinned recovered frame farm job",
        PROP,
        |job| {
            job["session"].as_str() == Some("film")
                && job["total"].as_u64() == Some(1)
                && job["stage"].as_str() == Some("complete")
                && job["verified"].as_u64() == Some(1)
                && job["home_frames"].as_u64() == Some(0)
                && job["lanes"].as_array().is_some_and(|lanes| {
                    lanes.iter().any(|lane| {
                        lane["id"].as_str() == Some(wid0.as_str())
                            && lane["verified"].as_u64() == Some(1)
                    })
                })
        },
    );
}

/// P-BB-23d-01 (5): property over random sparse/duplicate/unsorted frame subsets
/// of size 2..=8 rendered on one reused two-worker cluster. Every trial writes
/// exactly the deduplicated sorted frame set, partitions verified frames across
/// home and worker lanes, and matches the pre-rendered local oracle pixels.
#[test]
fn p_bb_23d_01_pbt_distributed_frame_order_equivalence() {
    let Some(_) = require_cycles(PROP) else {
        return;
    };
    require_blood(PROP);
    let oracle_sb = Sandbox::new("t23d-pbt-oracle").expect("pbt oracle sandbox");
    install_scene(&oracle_sb, "oracle", PROP, SCENE_SCRIPT);
    let oracle_frames: Vec<i32> = (0..=11).collect();
    let oracle_dir = oracle_sb.path("oracle-out");
    render_local_frames(&oracle_sb, "oracle", &oracle_dir, &oracle_frames, PROP);
    assert_files(&oracle_dir, &frame_names(&oracle_frames, "png"), PROP);
    let mut oracle_stats: BTreeMap<i32, ImageStats> = BTreeMap::new();
    for &frame in &oracle_frames {
        let stats = check_png(
            &oracle_dir.join(format!("frame_{frame:04}.png")),
            128,
            128,
            PROP,
        );
        oracle_stats.insert(frame, stats);
    }

    let cluster = FarmCluster::new("t23d-pbt", 2).expect("create pbt cluster");
    cluster
        .pair_all("film", Duration::from_secs(90))
        .unwrap_or_else(|error| {
            panic!(
                "{PROP}: pair pbt workers: {error:#}\n{}",
                cluster.home.dump_logs()
            )
        });
    install_scene(&cluster.home.sb, "film", PROP, SCENE_SCRIPT);

    let mut case = 0u32;
    bb_property(
        "P-BB-23d-01-5",
        4,
        gens::tuple((
            gens::u8_range(2..=8),
            gens::u8_range(0..=10),
            gens::bool(),
            gens::bool(),
        )),
        |_cx, (len_raw, start_raw, add_dup, reverse)| {
            let len = usize::from(len_raw);
            let max_start = 12usize - len;
            let start = i32::try_from(usize::from(start_raw) % (max_start + 1))
                .expect("computed start fits i32");
            let span = i32::try_from(len).expect("subset length fits i32");
            let mut frames: Vec<i32> = (start..start + span).collect();
            let unique: Vec<i32> = frames.clone();
            if add_dup {
                frames.push(start + span / 2);
            }
            if reverse {
                frames.reverse();
            }
            let out_dir = cluster.home.sb.path(format!("pbt-out-{case}"));
            let job_name = format!("pbt-order-{case}");
            let job_id = submit_bg_sequence(
                &cluster.home.sb,
                "film",
                json!({
                    "out_dir": path_str(&out_dir),
                    "frames": frames,
                    "width": 128u32,
                    "height": 128u32,
                    "samples": 1u32,
                    "engine": "CYCLES",
                    "device": "CPU",
                    "detail": true,
                    "job_name": job_name
                }),
                PROP,
            );
            case += 1;
            let waited = wait_job(&cluster.home.sb, "film", &job_id, 60_000, PROP);
            assert_eq!(
                waited["state"].as_str(),
                Some("succeeded"),
                "{PROP}: pbt job {job_name} did not succeed: {waited}"
            );
            let result = waited["result"].clone();
            assert_eq!(
                result["frames_rendered"].as_u64(),
                Some(unique.len() as u64),
                "{PROP}: frames_rendered for {frames:?}: {result}"
            );
            assert_eq!(
                result["frame_count"].as_u64(),
                Some(unique.len() as u64),
                "{PROP}: frame_count for {frames:?}: {result}"
            );
            let rows = result["frames"]
                .as_array()
                .unwrap_or_else(|| panic!("{PROP}: missing frame rows: {result}"));
            assert_eq!(
                rows.len(),
                unique.len(),
                "{PROP}: frame rows for {frames:?}: {result}"
            );
            for (row, expected) in rows.iter().zip(&unique) {
                assert_eq!(
                    row["frame"].as_i64(),
                    Some(i64::from(*expected)),
                    "{PROP}: row order for {frames:?}: {rows:?}"
                );
            }
            assert_files(&out_dir, &frame_names(&unique, "png"), PROP);
            assert_unique_frame_pngs(&out_dir, &unique, 128, 128, PROP);
            for frame in &unique {
                let stats = check_png(
                    &out_dir.join(format!("frame_{frame:04}.png")),
                    128,
                    128,
                    PROP,
                );
                let oracle = oracle_stats
                    .get(frame)
                    .unwrap_or_else(|| panic!("{PROP}: missing oracle frame {frame}"));
                assert_parity(&stats, oracle, 1.0, PROP);
            }
            let job = wait_complete_by_id(
                &cluster.home,
                &job_id,
                unique.len() as u64,
                "pbt distributed job",
                PROP,
            );
            let (_home_frames, lanes) = lane_breakdown(&job, unique.len() as u64, PROP);
            for id in lanes.keys() {
                assert!(
                    cluster.worker_ids.contains(id),
                    "{PROP}: unexpected lane id {id}: {job}"
                );
            }
            assert_eq!(job["retries"].as_u64(), Some(0), "{PROP}: retries: {job}");
            assert_eq!(
                job["stale_rejections"].as_u64(),
                Some(0),
                "{PROP}: stale_rejections: {job}"
            );
        },
    )
    .check();
}