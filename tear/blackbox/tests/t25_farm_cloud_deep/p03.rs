//! T25-deep cloud-mock tests (p03): keep-warm reuse across consecutive scenes
//! and sessions, scale-up and preset switching, dead warm pod replacement,
//! non-warm failure and SIGINT teardown, reconcile ownership and idle expiry,
//! a keep-warm reuse census property, and image-change pod replacement.
//!
//! Loopback provider stand-in only; zero real cloud calls.

use crate::farm_deep_common::cloud_mock::*;
use crate::farm_deep_common::*;
use anyhow::Result;
use ba_tear_bb::oracles::{ImageStats, file_blake3, read_image};
use ba_tear_bb::{
    Sandbox, assert_no_legacy_ba_code, bb_property, require_blood, require_cloud_mock,
    require_cycles, wait_until,
};
use serde_json::{Value, json};
use std::fs;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::process::ExitStatus;
use std::time::Duration;
use tear_pbt::prelude::*;

const RTX_5090_SKU: &str = "NVIDIA GeForce RTX 5090";
const RTX_4090_SKU: &str = "NVIDIA GeForce RTX 4090";
const RATE_5090: u64 = 2_500_000;
const RATE_4090: u64 = 1_200_000;
const RATE_L40S: u64 = 2_000_000;

fn hold_reaper_lock(sb: &Sandbox, provider: &str) -> fs::File {
    let dir = sb.state_dir.join("farm/cloud");
    mkdir_0700(&sb.state_dir.join("farm")).expect("mkdir farm state");
    mkdir_0700(&dir).expect("mkdir cloud state");
    let path = dir.join(format!("{provider}.reaper"));
    let file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .open(&path)
        .expect("open provider reaper lock");
    assert!(
        file.try_lock().is_ok(),
        "could not hold provider reaper lock at {path:?}"
    );
    file
}

fn build_scene(sb: &Sandbox, session: &str, shape: &str, rgb: [f32; 3], reset: bool, prop: &str) {
    let script = colored_scene_blood(shape, rgb[0], rgb[1], rgb[2], 1);
    let args: Vec<&str> = if reset {
        vec!["--reset", "--no-qa"]
    } else {
        vec!["--no-qa"]
    };
    let out = sb
        .run_blood(session, &script, &args)
        .expect("run Blood scene");
    out.assert_ok(prop);
}

fn render_one_cloud(
    sb: &Sandbox,
    session: &str,
    preset: &str,
    keep_warm: &str,
    out_dir: &Path,
    prop: &str,
) -> Value {
    let out_s = path_str(out_dir);
    let out = sb
        .ba_session(
            session,
            &[
                "render.sequence",
                "--provider",
                "lab",
                "--preset",
                preset,
                "--count",
                "1",
                "--cloud-only",
                "--keep-warm",
                keep_warm,
                "--width",
                "64",
                "--height",
                "36",
                "--frame_start",
                "1",
                "--frame_end",
                "1",
                "--samples",
                "1",
                "--out_dir",
                &out_s,
            ],
        )
        .expect("spawn cloud-only render.sequence");
    assert_redacted(&out, prop);
    ok_json(&out, prop)
}

fn assert_png_tint(path: &Path, width: u32, height: u32, axis: usize, prop: &str) -> ImageStats {
    let stats = read_image(path)
        .unwrap_or_else(|error| panic!("{prop}: {} is not a valid PNG: {error:#}", path.display()));
    assert_eq!(
        (stats.width, stats.height),
        (width, height),
        "{prop}: {} dimensions",
        path.display()
    );
    assert!(
        stats.mean_luma > 0.0,
        "{prop}: {} is blank/black (mean_luma={})",
        path.display(),
        stats.mean_luma
    );
    assert!(
        stats.non_black_frac > 0.0,
        "{prop}: {} is all black",
        path.display()
    );
    for (other, &value) in stats.mean_rgb.iter().enumerate() {
        if other == axis {
            continue;
        }
        assert!(
            stats.mean_rgb[axis] > value * 1.25 && stats.mean_rgb[axis] > value + 15.0,
            "{prop}: channel {axis} not dominant over {other}: mean_rgb={:?}",
            stats.mean_rgb
        );
    }
    let pixel_dominant = stats.rgba.as_chunks::<4>().0.iter().any(|px| {
        let rgb = [px[0], px[1], px[2]];
        rgb[axis] > 96
            && (0..3)
                .filter(|&other| other != axis)
                .all(|other| f64::from(rgb[axis]) > f64::from(rgb[other]) * 1.5)
    });
    assert!(
        pixel_dominant,
        "{prop}: no bright channel-{axis} dominant pixel (max_rgb={:?}, mean_rgb={:?})",
        stats.max_rgb, stats.mean_rgb
    );
    stats
}

fn png_count(dir: &Path) -> usize {
    fs::read_dir(dir)
        .map(|entries| {
            entries
                .flatten()
                .filter(|entry| entry.file_name().to_string_lossy().ends_with(".png"))
                .count()
        })
        .unwrap_or(0)
}

fn last_json_value(text: &str) -> Option<Value> {
    if let Ok(value) = serde_json::from_str::<Value>(text.trim()) {
        return Some(value);
    }
    for line in text.lines().rev() {
        let trimmed = line.trim();
        if (trimmed.starts_with('{') || trimmed.starts_with('['))
            && let Ok(value) = serde_json::from_str::<Value>(trimmed)
        {
            return Some(value);
        }
    }
    None
}

fn assert_child_clean(child: &ChildGuard, prop: &str) {
    let stdout = child.stdout_text();
    let stderr = child.stderr_text();
    for text in [stdout.as_str(), stderr.as_str()] {
        assert!(
            !text.contains(KEY),
            "{prop}: provider credential leaked in child output"
        );
        assert!(
            !text.contains("bkt1_"),
            "{prop}: join token leaked in child output"
        );
        assert!(
            !text.contains("panicked at "),
            "{prop}: child panicked:\n{text}"
        );
        assert_no_legacy_ba_code(prop, text);
    }
}

fn child_error_envelope(child: &ChildGuard, prop: &str) -> Value {
    assert_child_clean(child, prop);
    let stderr = child.stderr_text();
    let value = last_json_value(&stderr).unwrap_or_else(|| {
        panic!(
            "{prop}: child stderr has no JSON error envelope:\n{stderr}\nstdout:\n{}",
            child.stdout_text()
        )
    });
    assert_eq!(
        value["ok"], false,
        "{prop}: envelope ok must be false: {value}"
    );
    assert!(
        value
            .pointer("/error/code")
            .and_then(Value::as_str)
            .is_some_and(|code| !code.is_empty()),
        "{prop}: missing error.code: {value}"
    );
    assert!(
        value
            .pointer("/error/message")
            .and_then(Value::as_str)
            .is_some_and(|message| !message.is_empty()),
        "{prop}: missing error.message: {value}"
    );
    value
}

fn wait_child_exit(child: &mut ChildGuard, timeout: Duration, prop: &str) -> ExitStatus {
    match child.wait_exit(timeout) {
        Ok(status) => status,
        Err(error) => {
            child.kill_group();
            panic!(
                "{prop}: child did not exit within {timeout:?}: {error:#}\nstdout:\n{}\nstderr:\n{}",
                child.stdout_text(),
                child.stderr_text()
            );
        }
    }
}

fn rate_for(preset: &str) -> u64 {
    match preset {
        "rtx5090" => RATE_5090,
        "rtx4090" => RATE_4090,
        _ => RATE_L40S,
    }
}

fn seeded_reusable(count: u32, preset: &str, session: &str) -> u64 {
    let ready = match (session, preset) {
        ("film", "rtx5090") => 2,
        ("film", "rtx4090") => 2,
        ("other", "rtx5090") => 1,
        _ => 0,
    };
    ready.min(u64::from(count))
}

/// P-BB-25D-03-1: two consecutive cloud-only scenes in one session reuse the
/// same warm pod (one pod id/invite/tag, zero duplicate creates), a different
/// session creates its own second pod, frames match each distinct scene, and
/// farm down removes both pods, all worker PIDs, and every use lock.
#[test]
#[ignore = "cloud-mock"]
fn cloud_mock_bb_25d_03_keep_warm_reuses_across_consecutive_scenes_and_isolates_sessions()
-> Result<()> {
    let prop = "P-BB-25D-03-KEEPWARM";
    let Some(_) = require_cycles(prop) else {
        return Ok(());
    };
    require_blood(prop);
    let bins = require_cloud_mock(prop);
    let mock = CloudMock::new(Api::Runpod, bins.clone())?;
    let sb = new_cloud_home("t25d-03-keepwarm", &bins, &mock)?;
    let _reaper = hold_reaper_lock(&sb, "lab");
    let installed = install_lab(
        &sb,
        Api::Runpod,
        &[
            "--max-instances",
            "4",
            "--max-total-usd",
            "20",
            "--idle-shutdown-s",
            "600",
        ],
        prop,
    );
    assert_eq!(installed["installed"], "lab", "{prop}: {installed}");

    build_scene(&sb, "film", "box", [0.95, 0.05, 0.03], false, prop);
    let out_a = sb.work_dir.join("out-a");
    let json_a = render_one_cloud(&sb, "film", "rtx5090", "300s", &out_a, prop);
    assert_eq!(json_a["frames_rendered"], 1, "{prop}: {json_a}");
    let png_a = out_a.join("frame_0001.png");
    let img_a = assert_png_tint(&png_a, 64, 36, 0, prop);
    assert_eq!(
        mock.counts().creates,
        1,
        "{prop}: first render must create one pod"
    );
    assert_eq!(
        mock.counts().deletes,
        0,
        "{prop}: warm pod must not be deleted"
    );
    assert_eq!(mock.active_owned_pods(), 1, "{prop}");
    assert_eq!(mock.live_worker_pods(), 1, "{prop}");

    let st_a = farm_status(&sb, "film", "lab", prop);
    let rows_a = st_a["instances"]
        .as_array()
        .expect("instances after scene A");
    assert_eq!(rows_a.len(), 1, "{prop}: {st_a}");
    let row_a = &rows_a[0];
    assert_eq!(row_a["session"], "film", "{prop}: {row_a}");
    assert_eq!(row_a["preset"], "rtx5090", "{prop}: {row_a}");
    assert_eq!(row_a["retiring"], false, "{prop}: {row_a}");
    assert_eq!(row_a["keep_warm_s"], 300, "{prop}: {row_a}");
    assert_eq!(st_a["spent_micro"], 0, "{prop}: {st_a}");
    let invite_a = row_a["invite"].as_str().expect("invite A").to_owned();
    let id_a = row_a["id"].as_str().expect("id A").to_owned();
    let tag_a = row_a["tag"].as_str().expect("tag A").to_owned();
    assert!(
        is_lower_hex(&invite_a, 32),
        "{prop}: invite shape {invite_a}"
    );
    assert!(!id_a.is_empty(), "{prop}: empty pod id");
    assert!(tag_a.starts_with("ba-"), "{prop}: tag shape {tag_a}");

    build_scene(&sb, "film", "sphere", [0.04, 0.07, 0.95], true, prop);
    let out_b = sb.work_dir.join("out-b");
    let json_b = render_one_cloud(&sb, "film", "rtx5090", "300s", &out_b, prop);
    assert_eq!(json_b["frames_rendered"], 1, "{prop}: {json_b}");
    let png_b = out_b.join("frame_0001.png");
    let img_b = assert_png_tint(&png_b, 64, 36, 2, prop);
    assert_eq!(
        mock.counts().creates,
        1,
        "{prop}: same-session scene switch must reuse the warm pod"
    );
    assert_eq!(mock.counts().deletes, 0, "{prop}");
    assert_eq!(mock.active_owned_pods(), 1, "{prop}");
    assert_eq!(mock.live_worker_pods(), 1, "{prop}");
    let st_b = farm_status(&sb, "film", "lab", prop);
    let rows_b = st_b["instances"]
        .as_array()
        .expect("instances after scene B");
    assert_eq!(rows_b.len(), 1, "{prop}: {st_b}");
    let row_b = &rows_b[0];
    assert_eq!(
        row_b["invite"].as_str(),
        Some(invite_a.as_str()),
        "{prop}: warm invite changed"
    );
    assert_eq!(
        row_b["id"].as_str(),
        Some(id_a.as_str()),
        "{prop}: warm pod id changed"
    );
    assert_eq!(
        row_b["tag"].as_str(),
        Some(tag_a.as_str()),
        "{prop}: warm tag changed"
    );
    assert_eq!(st_b["spent_micro"], 0, "{prop}: {st_b}");
    assert_ne!(
        file_blake3(&png_a)?,
        file_blake3(&png_b)?,
        "{prop}: distinct scenes rendered identical frames"
    );
    assert!(
        (img_a.mean_rgb[0] - img_b.mean_rgb[0]).abs() > 5.0,
        "{prop}: red channel did not move between distinct scenes"
    );
    assert!(
        (img_a.mean_rgb[2] - img_b.mean_rgb[2]).abs() > 5.0,
        "{prop}: blue channel did not move between distinct scenes"
    );

    build_scene(&sb, "other", "cylinder", [0.05, 0.92, 0.08], false, prop);
    let out_c = sb.work_dir.join("out-c");
    let json_c = render_one_cloud(&sb, "other", "rtx5090", "300s", &out_c, prop);
    assert_eq!(json_c["frames_rendered"], 1, "{prop}: {json_c}");
    assert_png_tint(&out_c.join("frame_0001.png"), 64, 36, 1, prop);
    assert_eq!(
        mock.counts().creates,
        2,
        "{prop}: different session must create its own warm pod"
    );
    assert_eq!(mock.active_owned_pods(), 2, "{prop}");
    assert_eq!(mock.live_worker_pods(), 2, "{prop}");
    let st_c = farm_status(&sb, "other", "lab", prop);
    let rows_c = st_c["instances"]
        .as_array()
        .expect("instances after scene C");
    assert_eq!(rows_c.len(), 2, "{prop}: {st_c}");
    let film_rows = rows_c.iter().filter(|r| r["session"] == "film").count();
    let other_rows = rows_c.iter().filter(|r| r["session"] == "other").count();
    assert_eq!(
        (film_rows, other_rows),
        (1, 1),
        "{prop}: session scoping broken: {st_c}"
    );
    let other_invite = rows_c
        .iter()
        .find(|r| r["session"] == "other")
        .and_then(|r| r["invite"].as_str())
        .map(str::to_owned)
        .expect("other row invite");
    assert_ne!(
        other_invite, invite_a,
        "{prop}: sessions must not share a warm pod"
    );
    assert_eq!(st_c["spent_micro"], 0, "{prop}: {st_c}");

    let down = farm_down(&sb, "film", "lab");
    let down_json = ok_json(&down, prop);
    assert_eq!(down_json["instances"], json!([]), "{prop}: {down_json}");
    assert!(
        down_json["spent_micro"]
            .as_u64()
            .is_some_and(|spent| spent > 0),
        "{prop}: {down_json}"
    );
    assert_eq!(mock.counts().creates, 2, "{prop}");
    assert_eq!(mock.counts().deletes, 2, "{prop}");
    assert_eq!(mock.active_owned_pods(), 0, "{prop}");
    assert_eq!(mock.live_worker_pods(), 0, "{prop}");
    assert!(
        mock.all_recorded_pids_dead(),
        "{prop}: worker pid survived down"
    );
    assert!(no_use_locks(&sb), "{prop}: orphan use lock after down");
    mock.assert_clean(prop);
    sb.shutdown_session("film");
    sb.shutdown_session("other");
    Ok(())
}

/// P-BB-25D-03-2: keep-warm scale-up partially reuses one warm pod and creates
/// the missing pod, a different preset never reuses the existing SKU, a dead
/// warm pod is retired/deleted and replaced while the healthy warm pod is
/// reused, and farm down leaves zero active pods and dead PIDs.
#[test]
#[ignore = "cloud-mock"]
fn cloud_mock_bb_25d_03_keep_warm_scale_up_preset_switch_and_dead_pod_replace() -> Result<()> {
    let prop = "P-BB-25D-03-SCALE";
    let bins = require_cloud_mock(prop);
    let mock = CloudMock::new(Api::Runpod, bins.clone())?;
    let sb = new_cloud_home("t25d-03-scale", &bins, &mock)?;
    let _reaper = hold_reaper_lock(&sb, "lab");
    let installed = install_lab(
        &sb,
        Api::Runpod,
        &[
            "--max-instances",
            "4",
            "--max-total-usd",
            "20",
            "--idle-shutdown-s",
            "600",
        ],
        prop,
    );
    assert_eq!(installed["installed"], "lab", "{prop}: {installed}");

    let up_a = ok_json(
        &farm_up(&sb, "film", "lab", "rtx5090", 1, "300s", &[]),
        prop,
    );
    assert_eq!(up_a["created"], 1, "{prop}: {up_a}");
    assert_eq!(up_a["reused"], 0, "{prop}: {up_a}");
    assert_eq!(mock.counts().creates, 1, "{prop}");
    assert_eq!(mock.active_owned_pods(), 1, "{prop}");
    assert_eq!(mock.live_worker_pods(), 1, "{prop}");

    let up_b = ok_json(
        &farm_up(&sb, "film", "lab", "rtx5090", 2, "300s", &[]),
        prop,
    );
    assert_eq!(
        up_b["reused"], 1,
        "{prop}: scale-up must reuse the healthy warm pod: {up_b}"
    );
    assert_eq!(
        up_b["created"], 1,
        "{prop}: scale-up must create exactly one extra pod: {up_b}"
    );
    assert_eq!(
        mock.counts().creates,
        2,
        "{prop}: scale-up must not duplicate pods"
    );
    assert_eq!(mock.active_owned_pods(), 2, "{prop}");
    assert_eq!(mock.live_worker_pods(), 2, "{prop}");

    let up_c = ok_json(
        &farm_up(&sb, "film", "lab", "rtx4090", 1, "300s", &[]),
        prop,
    );
    assert_eq!(
        up_c["created"], 1,
        "{prop}: preset switch must create one pod: {up_c}"
    );
    assert_eq!(
        up_c["reused"], 0,
        "{prop}: preset switch must not reuse a different preset: {up_c}"
    );
    assert_eq!(mock.counts().creates, 3, "{prop}");
    assert_eq!(mock.active_owned_pods(), 3, "{prop}");
    assert_eq!(mock.live_worker_pods(), 3, "{prop}");
    assert_eq!(
        mock.attempted_gpus(),
        vec![
            RTX_5090_SKU.to_owned(),
            RTX_5090_SKU.to_owned(),
            RTX_4090_SKU.to_owned(),
        ],
        "{prop}: attempted provider SKU order"
    );
    let st_c = farm_status(&sb, "film", "lab", prop);
    let rows_c = st_c["instances"]
        .as_array()
        .expect("instances after preset switch");
    assert_eq!(rows_c.len(), 3, "{prop}: {st_c}");
    assert_eq!(
        rows_c.iter().filter(|r| r["preset"] == "rtx5090").count(),
        2,
        "{prop}: {st_c}"
    );
    assert_eq!(
        rows_c.iter().filter(|r| r["preset"] == "rtx4090").count(),
        1,
        "{prop}: {st_c}"
    );

    let dead_row = rows_c
        .iter()
        .find(|r| r["preset"] == "rtx5090")
        .expect("rtx5090 row");
    let dead_invite = dead_row["invite"].as_str().expect("dead invite").to_owned();
    let dead_id = dead_row["id"].as_str().expect("dead id").to_owned();
    assert!(
        mock.kill_pod(&dead_id, Some("EXITED")),
        "{prop}: pod {dead_id} missing from mock"
    );
    assert_eq!(
        mock.live_worker_pods(),
        2,
        "{prop}: killed pod still has a live worker"
    );
    let health = admin_cmd(&sb, &["health", &dead_invite, "terminated"]);
    health.assert_ok(prop);
    let rec_json = ok_json(&farm_reconcile(&sb, "film", "lab"), prop);
    let rec_rows = rec_json["instances"]
        .as_array()
        .expect("instances after reconcile");
    assert_eq!(
        rec_rows.len(),
        2,
        "{prop}: dead warm pod was not retired: {rec_json}"
    );
    assert!(
        rec_rows
            .iter()
            .all(|r| r["invite"].as_str() != Some(dead_invite.as_str())),
        "{prop}: dead row survived reconcile: {rec_json}"
    );
    assert!(
        rec_rows
            .iter()
            .all(|r| r["id"].as_str() != Some(dead_id.as_str())),
        "{prop}: dead pod id survived reconcile: {rec_json}"
    );
    assert_eq!(mock.counts().deletes, 1, "{prop}: dead pod was not deleted");
    assert_eq!(mock.active_owned_pods(), 2, "{prop}");
    assert_eq!(mock.live_worker_pods(), 2, "{prop}");

    let up_d = ok_json(
        &farm_up(&sb, "film", "lab", "rtx5090", 2, "300s", &[]),
        prop,
    );
    assert_eq!(
        up_d["reused"], 1,
        "{prop}: healthy warm pod must be reused: {up_d}"
    );
    assert_eq!(
        up_d["created"], 1,
        "{prop}: dead pod must be replaced: {up_d}"
    );
    assert_eq!(mock.counts().creates, 4, "{prop}");
    assert_eq!(mock.active_owned_pods(), 3, "{prop}");
    assert_eq!(mock.live_worker_pods(), 3, "{prop}");
    let st_d = farm_status(&sb, "film", "lab", prop);
    let rows_d = st_d["instances"]
        .as_array()
        .expect("instances after replacement");
    assert_eq!(rows_d.len(), 3, "{prop}: {st_d}");
    assert_eq!(
        rows_d.iter().filter(|r| r["preset"] == "rtx5090").count(),
        2,
        "{prop}: {st_d}"
    );
    assert_eq!(
        rows_d.iter().filter(|r| r["preset"] == "rtx4090").count(),
        1,
        "{prop}: {st_d}"
    );
    assert!(
        rows_d
            .iter()
            .all(|r| r["invite"].as_str() != Some(dead_invite.as_str())),
        "{prop}: dead row returned: {st_d}"
    );

    let down_json = ok_json(&farm_down(&sb, "film", "lab"), prop);
    assert_eq!(down_json["instances"], json!([]), "{prop}: {down_json}");
    assert!(
        down_json["spent_micro"]
            .as_u64()
            .is_some_and(|spent| spent > 0),
        "{prop}: {down_json}"
    );
    assert_eq!(mock.counts().creates, 4, "{prop}");
    assert_eq!(mock.counts().deletes, 4, "{prop}");
    assert_eq!(mock.active_owned_pods(), 0, "{prop}");
    assert_eq!(mock.live_worker_pods(), 0, "{prop}");
    assert!(
        mock.all_recorded_pids_dead(),
        "{prop}: worker pid survived down"
    );
    assert!(no_use_locks(&sb), "{prop}: orphan use lock after down");
    mock.assert_clean(prop);
    sb.shutdown_session("film");
    Ok(())
}

/// P-BB-25D-03-3: a non-warm cloud-only render whose pod Cycles worker fails
/// mid-run surfaces a structured error and tears down to zero pods, while a
/// non-warm render whose CLI receives SIGINT retires its pod without a CLI
/// lease drop and settles to zero owned pods and dead worker PIDs.
#[test]
#[ignore = "cloud-mock"]
fn cloud_mock_bb_25d_03_non_warm_render_failure_and_sigint_zero_pods() -> Result<()> {
    let prop = "P-BB-25D-03-FAIL";
    let Some(real_cycles) = require_cycles(prop) else {
        return Ok(());
    };
    require_blood(prop);
    let bins = require_cloud_mock(prop);
    let slow = SlowCyclesRuntime::from_bins(&bins, &real_cycles, 1.0, "t25d03")?;

    {
        let mock = CloudMock::new(Api::Runpod, slow.bins.clone())?;
        let sb = new_cloud_home("t25d-03-render-fail", &slow.bins, &mock)?;
        let installed = install_lab(
            &sb,
            Api::Runpod,
            &["--max-instances", "2", "--idle-shutdown-s", "600"],
            prop,
        );
        assert_eq!(installed["installed"], "lab", "{prop}: {installed}");
        build_scene(&sb, "film", "box", [0.95, 0.05, 0.03], false, prop);
        let out_dir = sb.work_dir.join("out-fail");
        let out_s = path_str(&out_dir);
        let mut cmd = sb.ba_cmd();
        cmd.args([
            "--session",
            "film",
            "render.sequence",
            "--provider",
            "lab",
            "--preset",
            "rtx5090",
            "--count",
            "1",
            "--cloud-only",
            "--width",
            "64",
            "--height",
            "36",
            "--frame_start",
            "1",
            "--frame_end",
            "4",
            "--samples",
            "1",
            "--out_dir",
            out_s.as_str(),
        ]);
        let mut child = ChildGuard::spawn(cmd, &sb.logs_dir, "render-cycles-fail")?;
        let active = wait_until(
            Duration::from_secs(45),
            Duration::from_millis(25),
            &format!("{prop}: cloud render published its first frame"),
            || {
                if let Some(status) = child.try_wait() {
                    panic!(
                        "{prop}: render ended before failure injection: {status:?}\n{}",
                        child.stderr_text()
                    );
                }
                png_count(&out_dir) >= 1 && mock.active_owned_pods() == 1
            },
        );
        if let Err(error) = active {
            panic!("{prop}: {error:#}\n{}", child.stderr_text());
        }
        let pod_rt = {
            let guard = mock.lock();
            guard
                .machines
                .iter()
                .filter(|machine| machine.exists)
                .find_map(|machine| machine.pod.as_ref().map(|pod| pod.sb.runtime_dir.clone()))
        }
        .expect("cloud pod runtime directory");
        fs::write(pod_rt.join("cycles-fail"), "1\n")?;
        let exit = wait_child_exit(&mut child, Duration::from_secs(45), prop);
        assert!(
            !exit.success(),
            "{prop}: injected Cycles failure render succeeded"
        );
        assert!(
            exit.code().is_some(),
            "{prop}: render died to a signal instead of reporting failure"
        );
        let env = child_error_envelope(&child, prop);
        assert_eq!(env["ok"], false, "{prop}: {env}");
        let published = png_count(&out_dir);
        assert!(
            (1..4).contains(&published),
            "{prop}: expected a mid-run partial frame set, got {published}"
        );
        wait_until(
            Duration::from_secs(30),
            Duration::from_millis(100),
            &format!("{prop}: failed non-warm render tears down to zero pods"),
            || {
                mock.active_owned_pods() == 0
                    && mock.all_recorded_pids_dead()
                    && read_ledger(&sb, "lab").is_ok_and(|ledger| ledger["instances"] == json!([]))
            },
        )
        .unwrap_or_else(|error| panic!("{prop}: {error:#}"));
        assert_eq!(mock.counts().creates, 1, "{prop}");
        assert_eq!(mock.counts().deletes, 1, "{prop}");
        assert_eq!(mock.live_worker_pods(), 0, "{prop}");
        let spent = read_ledger(&sb, "lab")?["spent_micro"]
            .as_u64()
            .unwrap_or(0);
        assert!(spent > 0, "{prop}: failed render did not settle spend");
        assert!(
            no_held_use_locks(&sb),
            "{prop}: .use lock still held after failed render"
        );
        let _ = ok_json(&farm_down(&sb, "film", "lab"), prop);
        assert!(
            no_use_locks(&sb),
            "{prop}: orphan use lock after failed render + down"
        );
        mock.assert_clean(prop);
    }

    {
        let mock = CloudMock::new(Api::Runpod, slow.bins.clone())?;
        mock.lock().pod_cycles_delay_s = 0.8;
        let sb = new_cloud_home("t25d-03-sigint", &slow.bins, &mock)?;
        let installed = install_lab(
            &sb,
            Api::Runpod,
            &["--max-instances", "2", "--idle-shutdown-s", "600"],
            prop,
        );
        assert_eq!(installed["installed"], "lab", "{prop}: {installed}");
        build_scene(&sb, "film", "box", [0.95, 0.05, 0.03], false, prop);
        let out_dir = sb.work_dir.join("out-sigint");
        let out_s = path_str(&out_dir);
        let mut cmd = sb.ba_cmd();
        cmd.args([
            "--session",
            "film",
            "render.sequence",
            "--provider",
            "lab",
            "--preset",
            "rtx5090",
            "--count",
            "1",
            "--cloud-only",
            "--width",
            "64",
            "--height",
            "36",
            "--frame_start",
            "1",
            "--frame_end",
            "8",
            "--samples",
            "1",
            "--out_dir",
            out_s.as_str(),
        ]);
        let mut child = ChildGuard::spawn(cmd, &sb.logs_dir, "render-sigint")?;
        let active = wait_until(
            Duration::from_secs(60),
            Duration::from_millis(50),
            &format!("{prop}: cloud render actively producing frames"),
            || {
                if let Some(status) = child.try_wait() {
                    panic!(
                        "{prop}: render finished before SIGINT could be delivered: {status:?}\n{}",
                        child.stderr_text()
                    );
                }
                mock.active_owned_pods() == 1
                    && mock.live_worker_pods() == 1
                    && png_count(&out_dir) >= 1
                    && read_ledger(&sb, "lab").is_ok_and(|ledger| {
                        ledger["instances"]
                            .as_array()
                            .is_some_and(|rows| rows.len() == 1 && rows[0]["id"].is_string())
                    })
            },
        );
        if let Err(error) = active {
            panic!("{prop}: {error:#}\n{}", child.stderr_text());
        }
        assert!(
            child.signal(libc::SIGINT),
            "{prop}: failed to signal render CLI"
        );
        let exit = wait_child_exit(&mut child, Duration::from_secs(15), prop);
        assert!(!exit.success(), "{prop}: render succeeded despite SIGINT");
        assert_child_clean(&child, prop);
        assert_eq!(mock.counts().creates, 1, "{prop}");
        wait_until(
            Duration::from_secs(60),
            Duration::from_millis(200),
            &format!("{prop}: SIGINT teardown retires the pod"),
            || {
                mock.active_owned_pods() == 0
                    && mock.all_recorded_pids_dead()
                    && read_ledger(&sb, "lab").is_ok_and(|ledger| ledger["instances"] == json!([]))
            },
        )
        .unwrap_or_else(|error| panic!("{prop}: {error:#}\n{}", child.stdout_text()));
        let rec_json = ok_json(&farm_reconcile(&sb, "film", "lab"), prop);
        assert_eq!(rec_json["instances"], json!([]), "{prop}: {rec_json}");
        assert!(
            rec_json["spent_micro"]
                .as_u64()
                .is_some_and(|spent| spent > 0),
            "{prop}: {rec_json}"
        );
        assert_eq!(mock.counts().creates, 1, "{prop}");
        assert_eq!(mock.counts().deletes, 1, "{prop}");
        assert_eq!(mock.active_owned_pods(), 0, "{prop}");
        assert_eq!(mock.live_worker_pods(), 0, "{prop}");
        assert!(
            mock.all_recorded_pids_dead(),
            "{prop}: worker pid survived SIGINT teardown"
        );
        assert!(
            no_use_locks(&sb),
            "{prop}: orphan use lock after SIGINT teardown"
        );
        mock.assert_clean(prop);
    }
    Ok(())
}

/// P-BB-25D-03-4: reconcile retains a healthy unexpired warm pod and never
/// touches unrelated, different-provider, or owned-tag-plus-character foreign
/// pods; farm down removes a live warm pod while sparing all foreign pods; an
/// expired short keep-warm pod is retired by reconcile with foreign pods
/// still alive; keep-warm above provider idle limits is refused before HTTP.
#[test]
#[ignore = "cloud-mock"]
fn cloud_mock_bb_25d_03_reconcile_keeps_warm_down_spares_foreign_and_expiry_retires() -> Result<()>
{
    let prop = "P-BB-25D-03-FOREIGN";
    let bins = require_cloud_mock(prop);
    let mock = CloudMock::new(Api::Runpod, bins.clone())?;
    let sb = new_cloud_home("t25d-03-foreign", &bins, &mock)?;
    let _reaper = hold_reaper_lock(&sb, "lab");
    let installed = install_lab(
        &sb,
        Api::Runpod,
        &[
            "--max-instances",
            "4",
            "--max-total-usd",
            "20",
            "--idle-shutdown-s",
            "600",
        ],
        prop,
    );
    assert_eq!(installed["installed"], "lab", "{prop}: {installed}");
    let provider_id = ledger_provider_id(&sb, "lab")?;
    assert!(
        is_lower_hex(&provider_id, 12),
        "{prop}: provider_id shape {provider_id}"
    );
    mock.add_foreign_pod("foreign-1", "other-unrelated-pod", RTX_5090_SKU);
    mock.add_foreign_pod(
        "foreign-2",
        "ba-ffffffffffff-0123456789abcdef",
        RTX_5090_SKU,
    );
    assert_eq!(mock.foreign_pods_alive(), 2, "{prop}");

    let up = ok_json(
        &farm_up(&sb, "film", "lab", "rtx5090", 1, "300s", &[]),
        prop,
    );
    assert_eq!(up["created"], 1, "{prop}: {up}");
    assert_eq!(mock.counts().creates, 1, "{prop}");
    assert_eq!(mock.active_owned_pods(), 1, "{prop}");
    let st = farm_status(&sb, "film", "lab", prop);
    let owned_tag = st["instances"][0]["tag"]
        .as_str()
        .expect("owned tag")
        .to_owned();
    let prefix = format!("ba-{provider_id}-");
    let owned_suffix = owned_tag.strip_prefix(&prefix).expect("owned tag prefix");
    assert!(
        is_lower_hex(owned_suffix, 16),
        "{prop}: owned tag shape {owned_tag}"
    );
    mock.add_foreign_pod("foreign-3", &format!("{owned_tag}x"), RTX_5090_SKU);
    assert_eq!(mock.foreign_pods_alive(), 3, "{prop}");

    let rec_json = ok_json(&farm_reconcile(&sb, "film", "lab"), prop);
    let rec_rows = rec_json["instances"]
        .as_array()
        .expect("reconcile instances");
    assert_eq!(
        rec_rows.len(),
        1,
        "{prop}: reconcile must retain an unexpired warm pod: {rec_json}"
    );
    assert_eq!(
        rec_rows[0]["invite"].as_str(),
        st["instances"][0]["invite"].as_str(),
        "{prop}: warm row changed: {rec_json}"
    );
    assert_eq!(
        mock.counts().deletes,
        0,
        "{prop}: reconcile deleted a live warm pod"
    );
    assert_eq!(mock.active_owned_pods(), 1, "{prop}");
    assert_eq!(mock.live_worker_pods(), 1, "{prop}");
    assert_eq!(
        mock.foreign_pods_alive(),
        3,
        "{prop}: reconcile touched foreign pods"
    );
    assert!(
        no_held_use_locks(&sb),
        "{prop}: reconcile left a held use lock"
    );
    mock.assert_clean(prop);

    let down_json = ok_json(&farm_down(&sb, "film", "lab"), prop);
    assert_eq!(down_json["instances"], json!([]), "{prop}: {down_json}");
    assert!(
        down_json["spent_micro"]
            .as_u64()
            .is_some_and(|spent| spent > 0),
        "{prop}: {down_json}"
    );
    assert_eq!(mock.counts().deletes, 1, "{prop}");
    assert_eq!(mock.active_owned_pods(), 0, "{prop}");
    assert_eq!(mock.live_worker_pods(), 0, "{prop}");
    assert!(
        mock.all_recorded_pids_dead(),
        "{prop}: owned worker alive after down"
    );
    assert_eq!(
        mock.foreign_pods_alive(),
        3,
        "{prop}: down touched foreign pods"
    );
    assert!(no_use_locks(&sb), "{prop}: orphan use lock after down");
    mock.assert_clean(prop);

    let installed = install_lab(
        &sb,
        Api::Runpod,
        &[
            "--max-instances",
            "4",
            "--max-total-usd",
            "20",
            "--idle-shutdown-s",
            "2",
        ],
        prop,
    );
    assert_eq!(installed["installed"], "lab", "{prop}: {installed}");
    let dry = sb.ba_session(
        "film",
        &[
            "farm",
            "up",
            "--provider",
            "lab",
            "--preset",
            "rtx5090",
            "--count",
            "1",
            "--keep-warm",
            "3s",
            "--dry-run",
        ],
    )?;
    let err = err_envelope_code(&dry, prop, "VALIDATION_ERROR", 2);
    assert!(
        err["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("invalid cloud limits or reservation")),
        "{prop}: unexpected limit error: {err}"
    );
    assert_eq!(
        mock.counts().creates,
        1,
        "{prop}: dry-run limit refusal created a pod"
    );

    let up_exp = ok_json(&farm_up(&sb, "film", "lab", "rtx5090", 1, "2s", &[]), prop);
    assert_eq!(up_exp["created"], 1, "{prop}: {up_exp}");
    assert_eq!(mock.counts().creates, 2, "{prop}");
    assert_eq!(mock.active_owned_pods(), 1, "{prop}");
    assert_eq!(mock.foreign_pods_alive(), 3, "{prop}");
    let exp_status = farm_status(&sb, "film", "lab", prop);
    let until = exp_status["instances"][0]["keep_warm_until"]
        .as_u64()
        .expect("keep_warm_until");
    wait_until(
        Duration::from_secs(15),
        Duration::from_millis(50),
        &format!("{prop}: warm pod keep-warm deadline passes"),
        || unix_now() > until,
    )
    .unwrap_or_else(|error| panic!("{prop}: {error:#}"));
    let rec_exp = ok_json(&farm_reconcile(&sb, "film", "lab"), prop);
    assert_eq!(
        rec_exp["instances"],
        json!([]),
        "{prop}: expired warm pod survived reconcile: {rec_exp}"
    );
    assert!(
        rec_exp["spent_micro"]
            .as_u64()
            .is_some_and(|spent| spent > 0),
        "{prop}: {rec_exp}"
    );
    assert_eq!(mock.counts().deletes, 2, "{prop}");
    assert_eq!(mock.active_owned_pods(), 0, "{prop}");
    assert_eq!(mock.live_worker_pods(), 0, "{prop}");
    assert!(
        mock.all_recorded_pids_dead(),
        "{prop}: expired worker alive"
    );
    assert_eq!(
        mock.foreign_pods_alive(),
        3,
        "{prop}: expiry reconcile touched foreign pods"
    );
    assert!(
        no_use_locks(&sb),
        "{prop}: orphan use lock after expiry reconcile"
    );
    mock.assert_clean(prop);
    sb.shutdown_session("film");
    Ok(())
}

/// P-BB-25D-03-PBT: over valid seeded ledger rows mixing same/other session,
/// matching/other preset, id present/absent, expired/unexpired, and
/// retiring/non-retiring, farm up --dry-run computes the exact reusable/new
/// census and reservation with zero provider HTTP requests and an unchanged
/// ledger.
#[test]
#[ignore = "cloud-mock"]
fn cloud_mock_bb_25d_03_pbt_keep_warm_reuse_census() {
    let prop = "P-BB-25D-03-PBT";
    let bins = require_cloud_mock(prop);
    let mock = CloudMock::new(Api::Runpod, bins.clone()).expect("cloud mock");
    let sb = new_cloud_home("t25d-03-pbt", &bins, &mock).expect("cloud sandbox");
    let installed = install_lab(
        &sb,
        Api::Runpod,
        &[
            "--max-instances",
            "16",
            "--max-total-usd",
            "100",
            "--max-usd-per-hour",
            "40",
            "--idle-shutdown-s",
            "600",
        ],
        prop,
    );
    assert_eq!(installed["installed"], "lab", "{prop}: {installed}");
    let provider_id = ledger_provider_id(&sb, "lab").expect("provider id");
    let now = unix_now();
    let invite = |slot: u32| format!("{slot:032x}");
    let suffix = |slot: u32| format!("{slot:016x}");
    let mut rows = vec![
        instance_row(
            &provider_id,
            &suffix(1),
            &invite(1),
            Some("live-a"),
            "film",
            "rtx5090",
            RATE_5090,
            now,
            false,
        ),
        instance_row(
            &provider_id,
            &suffix(2),
            &invite(2),
            Some("live-b"),
            "film",
            "rtx5090",
            RATE_5090,
            now,
            false,
        ),
        instance_row(
            &provider_id,
            &suffix(3),
            &invite(3),
            None,
            "film",
            "rtx5090",
            RATE_5090,
            now,
            false,
        ),
        instance_row(
            &provider_id,
            &suffix(4),
            &invite(4),
            Some("expired-d"),
            "film",
            "rtx5090",
            RATE_5090,
            now,
            false,
        ),
        instance_row(
            &provider_id,
            &suffix(5),
            &invite(5),
            Some("retiring-e"),
            "film",
            "rtx5090",
            RATE_5090,
            now,
            true,
        ),
        instance_row(
            &provider_id,
            &suffix(6),
            &invite(6),
            Some("other-session"),
            "other",
            "rtx5090",
            RATE_5090,
            now,
            false,
        ),
        instance_row(
            &provider_id,
            &suffix(7),
            &invite(7),
            Some("other-preset-a"),
            "film",
            "rtx4090",
            RATE_4090,
            now,
            false,
        ),
        instance_row(
            &provider_id,
            &suffix(8),
            &invite(8),
            Some("other-preset-b"),
            "film",
            "rtx4090",
            RATE_4090,
            now,
            false,
        ),
    ];
    rows[3]["keep_warm_until"] = json!(now - 5);
    let existing_reserved: u64 = rows
        .iter()
        .map(|row| row["reserved_micro"].as_u64().expect("reserved"))
        .sum();
    let existing_hourly: u64 = rows
        .iter()
        .map(|row| row["rate_micro"].as_u64().expect("rate"))
        .sum();
    let mut seeded = read_ledger(&sb, "lab").expect("ledger");
    seeded["instances"] = Value::Array(rows);
    seeded["updated_at"] = json!(now);
    write_ledger(&sb, "lab", &seeded).expect("write seeded ledger");
    let seeded_instances = seeded["instances"].clone();

    let cases = gens::constant_from(vec![
        (1u32, "rtx5090", "film"),
        (2u32, "rtx5090", "film"),
        (4u32, "rtx5090", "film"),
        (3u32, "rtx4090", "film"),
        (2u32, "rtx5090", "other"),
        (3u32, "l40s", "extra"),
    ]);
    bb_property(prop, 6, cases, |_cx, (count, preset, session)| {
        let count_s = count.to_string();
        let args = [
            "farm",
            "up",
            "--provider",
            "lab",
            "--preset",
            preset,
            "--count",
            count_s.as_str(),
            "--keep-warm",
            "300s",
            "--dry-run",
        ];
        let out = sb.ba_session(session, &args).expect("farm up dry-run");
        prop_assert!(out.success(), "{prop}: dry-run failed: {}", out.summary());
        let value = ok_json(&out, prop);
        let new = value["new"].as_u64().expect("new count");
        let reusable = value["reusable_if_ready"].as_u64().expect("reusable count");
        let expected_reusable = seeded_reusable(count, preset, session);
        prop_assert_eq!(value["dry_run"], true, "{prop}: not a dry run: {value}");
        prop_assert_eq!(value["provider"].as_str(), Some("lab"), "{prop}: {value}");
        prop_assert_eq!(value["preset"].as_str(), Some(preset), "{prop}: {value}");
        prop_assert_eq!(
            reusable,
            expected_reusable,
            "{prop}: reusable census ({count},{preset},{session}): {value}"
        );
        prop_assert_eq!(
            new,
            u64::from(count) - expected_reusable,
            "{prop}: new census ({count},{preset},{session}): {value}"
        );
        prop_assert_eq!(
            new + reusable,
            u64::from(count),
            "{prop}: census does not sum to requested count: {value}"
        );
        let reservation = &value["reservation"];
        let unit = reservation["unit_micro"].as_u64().expect("unit_micro");
        let additional = reservation["additional_micro"]
            .as_u64()
            .expect("additional_micro");
        let total = reservation["total_micro"].as_u64().expect("total_micro");
        let hourly = reservation["hourly_micro"].as_u64().expect("hourly_micro");
        let rate = rate_for(preset);
        prop_assert_eq!(
            unit,
            charge_micro(rate, 3600),
            "{prop}: unit reservation ({preset}): {value}"
        );
        prop_assert_eq!(
            additional,
            unit * new,
            "{prop}: additional reservation ({count},{preset},{session}): {value}"
        );
        prop_assert_eq!(
            total,
            existing_reserved + additional,
            "{prop}: total reservation ({count},{preset},{session}): {value}"
        );
        prop_assert_eq!(
            hourly,
            existing_hourly + rate * new,
            "{prop}: hourly reservation ({count},{preset},{session}): {value}"
        );
        let counts = mock.counts();
        prop_assert_eq!(
            counts.requests,
            0,
            "{prop}: dry-run contacted the provider: {counts:?}"
        );
        prop_assert_eq!(counts.creates, 0, "{prop}: dry-run created pods");
        prop_assert_eq!(counts.quotes, 0, "{prop}: dry-run quoted a provider");
        prop_assert_eq!(counts.lists, 0, "{prop}: dry-run listed provider pods");
        prop_assert_eq!(
            counts.statuses,
            0,
            "{prop}: dry-run queried provider status"
        );
        prop_assert_eq!(counts.deletes, 0, "{prop}: dry-run deleted provider pods");
        let ledger = read_ledger(&sb, "lab").expect("ledger after dry run");
        prop_assert!(
            ledger["instances"] == seeded_instances,
            "{prop}: dry-run mutated ledger instances: {ledger}"
        );
        prop_assert_eq!(ledger["spent_micro"], 0, "{prop}: dry-run changed spend");
        prop_assert!(
            no_held_use_locks(&sb),
            "{prop}: dry-run left a held use lock"
        );
    })
    .check();
}

/// P-BB-25D-03-5: changing the provider image via set-image must not silently
/// reuse a warm pod created from the previous image; the next farm up creates
/// a new pod whose create body carries the new digest image, and down removes
/// both pods.
#[test]
#[ignore = "known-bug: crates/ba-cli/src/cloud/reuse.rs:24-28 and crates/ba-supervisor/src/farm/cloud.rs:56-82 omit container image from Instance and warm-pod reuse matching, so farm up after provider set-image silently reuses the stale-image pod (requires BA_TEAR_CLOUD_BIN_DIR)"]
fn p_bb_25d_03_known_bug_set_image_does_not_reuse_stale_warm_pod() -> Result<()> {
    let prop = "P-BB-25D-03-IMAGE";
    let bins = require_cloud_mock(prop);
    let mock = CloudMock::new(Api::Runpod, bins.clone())?;
    let sb = new_cloud_home("t25d-03-image", &bins, &mock)?;
    let _reaper = hold_reaper_lock(&sb, "lab");
    let installed = install_lab(
        &sb,
        Api::Runpod,
        &[
            "--max-instances",
            "2",
            "--max-total-usd",
            "20",
            "--idle-shutdown-s",
            "600",
        ],
        prop,
    );
    assert_eq!(installed["installed"], "lab", "{prop}: {installed}");

    let up1 = ok_json(
        &farm_up(&sb, "film", "lab", "rtx5090", 1, "300s", &[]),
        prop,
    );
    assert_eq!(up1["created"], 1, "{prop}: {up1}");
    assert_eq!(up1["reused"], 0, "{prop}: {up1}");
    let first_records = mock.create_records();
    assert_eq!(first_records.len(), 1, "{prop}: create records");
    assert_eq!(
        first_records[0].body["image"], IMAGE,
        "{prop}: first pod image"
    );
    let st1 = farm_status(&sb, "film", "lab", prop);
    let first_invite = st1["instances"][0]["invite"]
        .as_str()
        .expect("first invite")
        .to_owned();

    let set = sb.ba_session(
        "film",
        &["farm", "provider", "set-image", "lab", DIGEST_IMAGE],
    )?;
    let set_json = ok_json(&set, prop);
    assert_eq!(
        set_json["image"], DIGEST_IMAGE,
        "{prop}: set-image echo: {set_json}"
    );

    let up2 = ok_json(
        &farm_up(&sb, "film", "lab", "rtx5090", 1, "300s", &[]),
        prop,
    );
    let creates_after = mock.counts().creates;
    let records = mock.create_records();
    let second_image = records
        .get(1)
        .and_then(|record| record.body["image"].as_str())
        .map(str::to_owned);
    let st2 = farm_status(&sb, "film", "lab", prop);
    let rows2 = st2["instances"]
        .as_array()
        .expect("instances after image change");
    let second_invite = rows2
        .iter()
        .find(|row| row["invite"].as_str() != Some(first_invite.as_str()))
        .and_then(|row| row["invite"].as_str())
        .map(str::to_owned);
    let down_json = ok_json(&farm_down(&sb, "film", "lab"), prop);
    assert_eq!(down_json["instances"], json!([]), "{prop}: {down_json}");
    assert!(
        down_json["spent_micro"]
            .as_u64()
            .is_some_and(|spent| spent > 0),
        "{prop}: {down_json}"
    );
    assert_eq!(
        up2["reused"], 0,
        "{prop}: stale-image warm pod was reused after set-image: {up2}"
    );
    assert_eq!(
        up2["created"], 1,
        "{prop}: image change must create a new pod: {up2}"
    );
    assert_eq!(creates_after, 2, "{prop}: expected two provider creates");
    assert_eq!(records.len(), 2, "{prop}: expected two create records");
    assert_eq!(
        second_image.as_deref(),
        Some(DIGEST_IMAGE),
        "{prop}: replacement pod did not use the new image"
    );
    assert!(
        second_invite.is_some(),
        "{prop}: replacement row missing from status: {st2}"
    );
    assert_eq!(
        rows2.len(),
        2,
        "{prop}: stale and new pods must both be tracked: {st2}"
    );
    assert_eq!(
        mock.counts().deletes,
        2,
        "{prop}: both pods must be deleted"
    );
    assert_eq!(mock.active_owned_pods(), 0, "{prop}");
    assert_eq!(mock.live_worker_pods(), 0, "{prop}");
    assert!(
        mock.all_recorded_pids_dead(),
        "{prop}: worker pid survived down"
    );
    assert!(no_use_locks(&sb), "{prop}: orphan use lock after down");
    mock.assert_clean(prop);
    sb.shutdown_session("film");
    Ok(())
}
