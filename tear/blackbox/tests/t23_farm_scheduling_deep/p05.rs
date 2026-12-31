//! T23-deep P05: device-capability refusal, worker-selector authorization,
//! farm preflight reason matrix, cloud-only no-fallback, remote failure
//! recovery, and GPU-only routing.

use crate::farm_deep_common::*;
use anyhow::Result;
use ba_tear_bb::{
    Client, ErrorBody, ErrorCode, FarmCluster, FarmNode, PROTOCOL_VERSION, Reply, Sandbox,
    SandboxOpts, bb_property, require_blood, require_cycles, require_gpu, run_command, wait_until,
};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::path::Path;
use std::process::Command;
use std::time::{Duration, Instant};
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

const NO_CAMERA_SCRIPT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    s.sky(0.08, 0.12, 0.18)?
    let mat = s.material("Mat", baku.pbr(0.8, 0.25, 0.2, 0.1, 0.4))?
    let _ = s.box("Cube", 1.2, 1.2, 1.2)?.at(0.0, 0.0, 0.6)?.mat(mat)?
}
"#;

fn assert_hint(env: &Value, prop: &str) {
    assert!(
        env.pointer("/error/fix_hint")
            .and_then(Value::as_str)
            .is_some_and(|hint| !hint.is_empty()),
        "{prop}: error envelope missing fix_hint: {env}"
    );
}

fn err_reason<'a>(env: &'a Value, prop: &str) -> &'a str {
    env.pointer("/error/details/reason")
        .and_then(Value::as_str)
        .unwrap_or_else(|| panic!("{prop}: missing error.details.reason: {env}"))
}

fn available_workers(env: &Value, prop: &str) -> BTreeSet<String> {
    env.pointer("/error/details/available_workers")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_else(|| panic!("{prop}: missing error.details.available_workers: {env}"))
}

fn assert_no_pngs(dir: &Path, prop: &str) {
    let pngs = snapshot_pngs(dir);
    assert!(
        pngs.is_empty(),
        "{prop}: unexpected PNG frames in {}: {:?}",
        dir.display(),
        pngs.keys().collect::<Vec<_>>()
    );
}

fn preflight(client: &mut Client, params: Value, prop: &str) -> Reply {
    client
        .call("render.farm_preflight", params)
        .unwrap_or_else(|e| panic!("{prop}: render.farm_preflight call failed: {e}"))
}

fn expect_preflight_refusal(reply: Reply, reason: &str, prop: &str) -> ErrorBody {
    assert!(
        !reply.is_ok(),
        "{prop}: expected preflight refusal {reason}, got ok: {}",
        reply.result
    );
    let err = reply
        .error
        .unwrap_or_else(|| panic!("{prop}: missing refusal error body"));
    assert_eq!(err.code, ErrorCode::InvalidState, "{prop}: {err:?}");
    let details = err
        .details
        .as_ref()
        .unwrap_or_else(|| panic!("{prop}: missing error details: {err:?}"));
    assert_eq!(
        details["reason"].as_str(),
        Some(reason),
        "{prop}: unexpected preflight reason: {err:?}"
    );
    assert!(
        err.fix_hint.as_deref().is_some_and(|hint| !hint.is_empty()),
        "{prop}: refusal missing fix_hint: {err:?}"
    );
    err
}

fn cloud_only_args(dir: &Path) -> Vec<String> {
    vec![
        "render.sequence".to_owned(),
        "--cloud-only".to_owned(),
        "--out_dir".to_owned(),
        path_str(dir),
        "--frames".to_owned(),
        "1,2".to_owned(),
        "--width".to_owned(),
        "128".to_owned(),
        "--height".to_owned(),
        "128".to_owned(),
        "--samples".to_owned(),
        "1".to_owned(),
        "--engine".to_owned(),
        "CYCLES".to_owned(),
    ]
}

fn bounded_render_sequence_cmd(
    sandbox: &Sandbox,
    session: &str,
    params: &Value,
) -> Result<Command> {
    let mut cmd = sandbox.ba_cmd();
    let payload = serde_json::to_string(params)?;
    cmd.args(["--session", session, "render.sequence", "--json", &payload]);
    Ok(cmd)
}

/// A GPU device request on CPU-only daemons and workers never falls back to
/// CPU: unknown backend enums are schema errors, known GPU aliases fail with
/// INVALID_STATE before any farm dispatch, and Cycles worker invocations stay
/// at zero on both Home and the paired worker.
#[test]
fn p_bb_23d_05_accelerator_device_never_silently_falls_back_to_cpu_worker() -> Result<()> {
    let prop = "P-BB-23D-05-DEVICE";
    let Some(real) = require_cycles(prop) else {
        return Ok(());
    };
    require_blood(prop);
    let slow = SlowCyclesRuntime::new(&real, 0.0, "t23d05-dev")?;
    let cluster = FarmCluster::with_config(
        "t23d05-dev",
        1,
        json!({"loopback": true, "device": "CPU"}),
        Some(slow.bins.clone()),
    )?;
    cluster.pair_all("film", BOOT_WAIT)?;
    install_scene(&cluster.home.sb, "film", prop, SCENE_SCRIPT);
    let home = &cluster.home;
    let w0 = &cluster.workers[0];
    let wid0 = cluster.worker_ids[0].clone();
    clear_node_cycles_invocations(&home.sb);
    clear_node_cycles_invocations(&w0.sb);
    let seen_jobs = farm_job_ids(home);

    let mut case = 0u32;
    for dev in ["GPU", "METAL", "OPTIX"] {
        for pinned in [false, true] {
            let dir = home.sb.path(format!("dev-refuse-{case}"));
            case += 1;
            let mut params = json!({
                "out_dir": path_str(&dir),
                "frames": [1, 2],
                "width": 128,
                "height": 128,
                "samples": 1,
                "engine": "CYCLES",
                "device": dev,
            });
            if pinned {
                params["worker"] = json!(wid0);
            }
            let out = home
                .sb
                .ba_json("film", "render.sequence", &params)
                .unwrap_or_else(|e| panic!("{prop}: device {dev} pinned={pinned}: {e:#}"));
            let env = err_envelope_code(&out, prop, "INVALID_STATE", 5);
            let msg = env
                .pointer("/error/message")
                .and_then(Value::as_str)
                .unwrap_or("");
            let expected = format!(
                "device {dev} needs the GPU, but this daemon was started without GPU init (gpu = false)"
            );
            assert!(
                msg.contains(&expected),
                "{prop}: device {dev} pinned={pinned}: {env}"
            );
            assert_hint(&env, prop);
            assert!(
                dir_entries(&dir).is_empty(),
                "{prop}: device {dev} pinned={pinned} wrote files: {:?}",
                dir_entries(&dir)
            );
            assert_eq!(
                node_cycles_invocations(&home.sb),
                0,
                "{prop}: device {dev} pinned={pinned} invoked Home Cycles worker"
            );
            assert_eq!(
                node_cycles_invocations(&w0.sb),
                0,
                "{prop}: device {dev} pinned={pinned} invoked worker Cycles worker"
            );
        }
    }

    for dev in ["CUDA", "HIP", "ONEAPI", "VULKAN"] {
        let dir = home.sb.path(format!("dev-enum-{dev}"));
        let out = home
            .sb
            .ba_json(
                "film",
                "render.sequence",
                &json!({
                    "out_dir": path_str(&dir),
                    "frames": [1, 2],
                    "width": 128,
                    "height": 128,
                    "samples": 1,
                    "engine": "CYCLES",
                    "device": dev,
                }),
            )
            .unwrap_or_else(|e| panic!("{prop}: unsupported device {dev}: {e:#}"));
        let env = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
        let text = env.to_string().to_ascii_lowercase();
        assert!(
            text.contains("device"),
            "{prop}: unsupported device {dev} error must name device: {env}"
        );
        assert_hint(&env, prop);
        assert!(
            dir_entries(&dir).is_empty(),
            "{prop}: unsupported device {dev} wrote files: {:?}",
            dir_entries(&dir)
        );
        assert_eq!(
            node_cycles_invocations(&home.sb),
            0,
            "{prop}: unsupported device {dev} invoked Home Cycles worker"
        );
        assert_eq!(
            node_cycles_invocations(&w0.sb),
            0,
            "{prop}: unsupported device {dev} invoked worker Cycles worker"
        );
    }
    assert_eq!(
        farm_job_ids(home),
        seen_jobs,
        "{prop}: device refusals created farm jobs"
    );

    let fake = "a".repeat(64);
    let dev_gpu = FarmNode::with_policy(
        "t23d05-policy",
        "dev-gpu",
        &json!({"loopback": true, "device": "GPU"}),
        SandboxOpts::default(),
    )?;
    let out = dev_gpu.sb.ba_session("film", &["worker", "host", &fake])?;
    out.assert_err(prop);
    let text = format!("{}{}", out.stdout, out.stderr);
    assert!(
        text.contains("GPU admission is disabled"),
        "{prop}: GPU pin on CPU node must refuse admission: {text}"
    );
    assert!(
        text.contains("farm device policy"),
        "{prop}: GPU pin refusal must name farm device policy: {text}"
    );
    wait_until(
        Duration::from_secs(5),
        Duration::from_millis(50),
        "no broker after device policy rejection",
        || dev_gpu.broker_pids().is_empty(),
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}"));

    let unknown = FarmNode::with_policy(
        "t23d05-policy",
        "unknown-key",
        &json!({"loopback": true, "device": "CPU", "max_jobs": 4}),
        SandboxOpts::default(),
    )?;
    let out = unknown.sb.ba_session("film", &["worker", "host", &fake])?;
    out.assert_err(prop);
    let text = format!("{}{}", out.stdout, out.stderr);
    assert!(
        text.contains("unknown field"),
        "{prop}: unknown policy key must be rejected: {text}"
    );
    assert!(
        text.contains("max_jobs"),
        "{prop}: policy rejection must name the unknown key: {text}"
    );
    assert!(
        text.contains("farm-policy.json"),
        "{prop}: policy rejection must name farm-policy.json: {text}"
    );
    wait_until(
        Duration::from_secs(5),
        Duration::from_millis(50),
        "no broker after unknown policy key rejection",
        || unknown.broker_pids().is_empty(),
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}"));
    Ok(())
}

/// Pinned render.sequence selector refusals carry exact INVALID_STATE reasons
/// without echoing bogus/revoked selectors; an offline pinned wait never falls
/// back to Home and completes on the revived worker with home_frames == 0.
#[test]
fn p_bb_23d_05_worker_selector_refusals_and_offline_wait_recovery() -> Result<()> {
    let prop = "P-BB-23D-05-SELECTOR";
    let Some(_) = require_cycles(prop) else {
        return Ok(());
    };
    require_blood(prop);
    let cluster = FarmCluster::new("t23d05-sel", 2)?;
    let home = &cluster.home;
    let wid0 = cluster.worker_ids[0].clone();
    let wid1 = cluster.worker_ids[1].clone();
    cluster.pair_worker("s1", 0)?;
    cluster.pair_worker("s2", 1)?;
    wait_worker_idle(home, &wid0, BOOT_WAIT, prop);
    wait_worker_idle(home, &wid1, BOOT_WAIT, prop);
    install_scene(&home.sb, "s1", prop, SCENE_SCRIPT);
    install_scene(&home.sb, "other", prop, SCENE_SCRIPT);

    let seq_params = |dir: &Path, worker: &str, no_wait: bool| -> Value {
        json!({
            "out_dir": path_str(dir),
            "frames": [1, 2],
            "width": 64,
            "height": 48,
            "samples": 1,
            "engine": "CYCLES",
            "device": "CPU",
            "farm_calibration": "off",
            "worker": worker,
            "no_wait": no_wait,
        })
    };
    let seen_jobs = farm_job_ids(home);

    let unknown = "f".repeat(64);
    assert_ne!(unknown, wid0);
    assert_ne!(unknown, wid1);
    let bad_selectors = [
        unknown.clone(),
        "deadbeef".to_owned(),
        "sk-secret-selector-value".to_owned(),
    ];
    for (case, selector) in bad_selectors.iter().enumerate() {
        let dir = home.sb.path(format!("sel-unknown-{case}"));
        let out = home
            .sb
            .ba_json("s1", "render.sequence", &seq_params(&dir, selector, true))?;
        let env = err_envelope_code(&out, prop, "INVALID_STATE", 5);
        assert_eq!(
            err_reason(&env, prop),
            "unknown_offline_or_unauthorized",
            "{prop}: selector {selector}: {env}"
        );
        assert!(
            !out.stdout.contains(selector.as_str()) && !out.stderr.contains(selector.as_str()),
            "{prop}: bogus selector echoed: {}",
            out.summary()
        );
        let available = available_workers(&env, prop);
        assert!(available.contains("home"), "{prop}: {env}");
        assert!(available.contains(&wid0), "{prop}: {env}");
        assert!(!available.contains(selector.as_str()), "{prop}: {env}");
        assert_hint(&env, prop);
        assert!(dir_entries(&dir).is_empty(), "{prop}: refusal wrote files");
    }

    let other_dir = home.sb.path("sel-ungranted-session");
    let out = home.sb.ba_json(
        "other",
        "render.sequence",
        &seq_params(&other_dir, &wid0, true),
    )?;
    let env = err_envelope_code(&out, prop, "INVALID_STATE", 5);
    assert_eq!(
        err_reason(&env, prop),
        "session_not_granted",
        "{prop}: ungranted session: {env}"
    );
    let msg = env
        .pointer("/error/message")
        .and_then(Value::as_str)
        .unwrap_or("");
    assert!(
        msg.contains("no worker grant for this session"),
        "{prop}: ungranted session message: {env}"
    );
    assert_eq!(
        available_workers(&env, prop),
        BTreeSet::from(["home".to_owned()]),
        "{prop}: ungranted session available workers: {env}"
    );
    assert_hint(&env, prop);
    assert!(dir_entries(&other_dir).is_empty());

    let ungranted_dir = home.sb.path("sel-ungranted-worker");
    let out = home.sb.ba_json(
        "s1",
        "render.sequence",
        &seq_params(&ungranted_dir, &wid1, true),
    )?;
    let env = err_envelope_code(&out, prop, "INVALID_STATE", 5);
    assert_eq!(
        err_reason(&env, prop),
        "unknown_offline_or_unauthorized",
        "{prop}: ungranted worker from s1: {env}"
    );
    assert!(
        !out.stdout.contains(&wid1) && !out.stderr.contains(&wid1),
        "{prop}: ungranted worker id echoed: {}",
        out.summary()
    );
    let available = available_workers(&env, prop);
    assert!(available.contains("home"), "{prop}: {env}");
    assert!(available.contains(&wid0), "{prop}: {env}");
    assert!(!available.contains(&wid1), "{prop}: {env}");
    assert_hint(&env, prop);
    assert!(dir_entries(&ungranted_dir).is_empty());

    let st = home.status()?;
    let host0 = farm_worker(&st, &wid0)
        .and_then(|w| w["hostname"].as_str())
        .unwrap_or("")
        .to_owned();
    let host1 = farm_worker(&st, &wid1)
        .and_then(|w| w["hostname"].as_str())
        .unwrap_or("")
        .to_owned();
    assert!(!host0.is_empty(), "{prop}: worker hostname missing: {st}");
    assert_eq!(
        host0, host1,
        "{prop}: same-host workers must share hostname"
    );
    for wid in [wid0.as_str(), wid1.as_str()] {
        let grant = home.sb.ba_session("amb", &["worker", "host", wid])?;
        grant.assert_ok(prop);
    }
    install_scene(&home.sb, "amb", prop, SCENE_SCRIPT);
    let amb_dir = home.sb.path("sel-ambiguous");
    let out = home.sb.ba_json(
        "amb",
        "render.sequence",
        &seq_params(&amb_dir, &host0, true),
    )?;
    let env = err_envelope_code(&out, prop, "INVALID_STATE", 5);
    assert_eq!(
        err_reason(&env, prop),
        "ambiguous_worker",
        "{prop}: ambiguous hostname: {env}"
    );
    let matches: BTreeSet<String> = env
        .pointer("/error/details/matches")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    assert_eq!(
        matches,
        BTreeSet::from([wid0.clone(), wid1.clone()]),
        "{prop}: ambiguous matches: {env}"
    );
    assert_hint(&env, prop);
    assert!(dir_entries(&amb_dir).is_empty());

    kill_broker_hard(&cluster.workers[0], prop);
    wait_worker_state(
        home,
        &wid0,
        Duration::from_secs(20),
        "worker0 disconnected after SIGKILL",
        prop,
        |w| w.is_none_or(|row| matches!(row["state"].as_str(), Some("reconnecting" | "offline"))),
    );
    let offline_dir = home.sb.path("sel-offline");
    let out = home.sb.ba_json(
        "s1",
        "render.sequence",
        &seq_params(&offline_dir, &wid0, true),
    )?;
    let env = err_envelope_code(&out, prop, "INVALID_STATE", 5);
    assert_eq!(err_reason(&env, prop), "worker_offline", "{prop}: {env}");
    assert_eq!(
        env.pointer("/error/details/worker").and_then(Value::as_str),
        Some(wid0.as_str()),
        "{prop}: offline details.worker: {env}"
    );
    let available = available_workers(&env, prop);
    assert!(available.contains("home"), "{prop}: {env}");
    assert!(!available.contains(&wid0), "{prop}: {env}");
    assert!(!available.contains(&wid1), "{prop}: {env}");
    assert_hint(&env, prop);
    assert!(dir_entries(&offline_dir).is_empty());
    assert_eq!(
        farm_job_ids(home),
        seen_jobs,
        "{prop}: selector refusals created farm jobs"
    );

    let wait_dir = home.sb.path("sel-offline-wait");
    let seen_bg = farm_job_ids(home);
    let job_id = submit_bg_sequence(&home.sb, "s1", seq_params(&wait_dir, &wid0, false), prop);
    let hold_until = Instant::now() + Duration::from_millis(1200);
    wait_until(
        Duration::from_millis(4000),
        Duration::from_millis(25),
        "offline pinned wait hold elapsed",
        || Instant::now() >= hold_until,
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}"));
    let wait_state = ok_json(
        &home
            .sb
            .ba_json("s1", "job.status", &json!({"job_id": job_id}))?,
        prop,
    );
    assert_eq!(
        wait_state["state"].as_str(),
        Some("running"),
        "{prop}: offline pinned wait did not stay running: {wait_state}"
    );
    assert!(
        dir_entries(&wait_dir).is_empty(),
        "{prop}: offline pinned wait published frames before revival"
    );
    assert_eq!(
        farm_job_ids(home),
        seen_bg,
        "{prop}: offline pinned wait dispatched a farm job before revival"
    );

    let _pid = cluster.workers[0].resume_worker(&[])?;
    wait_worker_idle(home, &wid0, BOOT_WAIT, prop);
    let job = wait_new_complete_job(home, "s1", &seen_bg, Duration::from_secs(60), prop);
    assert_eq!(job["total"].as_u64(), Some(2), "{prop}: {job}");
    assert_eq!(job["verified"].as_u64(), Some(2), "{prop}: {job}");
    assert_eq!(
        job["home_frames"].as_u64(),
        Some(0),
        "{prop}: offline wait must complete on revived worker: {job}"
    );
    let lanes = job["lanes"].as_array().cloned().unwrap_or_default();
    assert!(
        lanes
            .iter()
            .any(|lane| lane["id"] == json!(wid0) && lane["verified"] == json!(2)),
        "{prop}: revived worker lane missing: {job}"
    );
    assert!(
        lanes.iter().all(|lane| lane["id"] != json!(wid1)),
        "{prop}: ungranted worker lane appeared: {job}"
    );
    let served = wait_job(&home.sb, "s1", &job_id, 30_000, prop);
    assert_eq!(
        served["state"].as_str(),
        Some("succeeded"),
        "{prop}: recovered job result: {served}"
    );
    assert_eq!(
        served["result"]["frames_rendered"].as_u64(),
        Some(2),
        "{prop}: recovered job result: {served}"
    );
    assert_eq!(
        served["result"]["device"].as_str(),
        Some("CPU"),
        "{prop}: recovered job result: {served}"
    );
    let frames = vec![1, 2];
    let expected_names = frame_names(&frames, "png");
    wait_until(
        Duration::from_secs(30),
        Duration::from_millis(50),
        "offline wait frames published",
        || dir_entries(&wait_dir) == expected_names,
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}"));
    assert_files(&wait_dir, &expected_names, prop);
    for frame in &frames {
        check_png(
            &wait_dir.join(format!("frame_{frame:04}.png")),
            64,
            48,
            prop,
        );
    }
    wait_worker_idle(home, &wid0, Duration::from_secs(20), prop);

    let rev = home.sb.ba(&["worker", "revoke", &wid1])?;
    rev.assert_ok(prop);
    assert_eq!(rev.stdout.trim(), format!("revoked {wid1}"));
    wait_worker_not_idle(home, &wid1, Duration::from_secs(20), prop);
    let seen_after = farm_job_ids(home);
    let revoked_dir = home.sb.path("sel-revoked");
    let out = home.sb.ba_json(
        "s1",
        "render.sequence",
        &seq_params(&revoked_dir, &wid1, true),
    )?;
    let env = err_envelope_code(&out, prop, "INVALID_STATE", 5);
    assert_eq!(
        err_reason(&env, prop),
        "unknown_offline_or_unauthorized",
        "{prop}: revoked worker selector: {env}"
    );
    assert!(
        !out.stdout.contains(&wid1) && !out.stderr.contains(&wid1),
        "{prop}: revoked worker id echoed: {}",
        out.summary()
    );
    let available = available_workers(&env, prop);
    assert!(available.contains("home"), "{prop}: {env}");
    assert!(available.contains(&wid0), "{prop}: {env}");
    assert!(!available.contains(&wid1), "{prop}: {env}");
    assert_hint(&env, prop);
    assert!(dir_entries(&revoked_dir).is_empty());
    assert_eq!(
        farm_job_ids(home),
        seen_after,
        "{prop}: revoked selector refusal created farm job"
    );
    Ok(())
}

/// P-BB-23D-05: render.farm_preflight reason matrix over ineligible scenes and
/// parameters plus a pinned render.sequence contrast: auto-ineligible
/// single-frame/small Cycles renders still succeed when pinned to a worker,
/// while not_cycles stays refused with zero output frames.
#[test]
fn p_bb_23d_05_pbt_farm_preflight_ineligible_reason_matrix() -> Result<()> {
    let prop = "P-BB-23D-05-PREFLIGHT";
    let Some(_) = require_cycles(prop) else {
        return Ok(());
    };
    require_blood(prop);
    let cluster = FarmCluster::new("t23d05-pf", 1)?;
    let home = &cluster.home;
    let wid0 = cluster.worker_ids[0].clone();
    cluster.pair_all("film", BOOT_WAIT)?;
    install_scene(&home.sb, "film", prop, SCENE_SCRIPT);
    let rec = home
        .sb
        .session_record("film")
        .unwrap_or_else(|| panic!("{prop}: missing film session record"));
    let mut client = Client::connect(&rec.socket_path, Some(rec.token.clone()))
        .unwrap_or_else(|e| panic!("{prop}: connect session socket: {e}"));

    let ok_dir = home.sb.path("pf-eligible");
    let reply = preflight(
        &mut client,
        json!({
            "out_dir": path_str(&ok_dir),
            "frames": [1, 2],
            "width": 256,
            "height": 256,
            "samples": 1,
            "engine": "CYCLES",
        }),
        prop,
    );
    let result = reply
        .expect_ok(prop)
        .unwrap_or_else(|e| panic!("{prop}: eligible preflight failed: {e}"));
    assert_eq!(result["eligible"], json!(true), "{prop}: {result}");
    assert_eq!(result["frame_count"].as_u64(), Some(2), "{prop}: {result}");
    assert_eq!(
        result["local_device"].as_str(),
        Some("CPU"),
        "{prop}: {result}"
    );
    assert!(
        result["estimated_scene_bytes"]
            .as_u64()
            .is_some_and(|n| n > 0),
        "{prop}: {result}"
    );
    assert!(
        result["estimated_local_render_s"]
            .as_f64()
            .is_some_and(|s| s > 0.0),
        "{prop}: {result}"
    );
    assert!(result["warnings"].as_array().is_some(), "{prop}: {result}");
    assert!(!ok_dir.exists(), "{prop}: preflight created out_dir");

    let not_cycles_dir = home.sb.path("pf-not-cycles");
    let err = expect_preflight_refusal(
        preflight(
            &mut client,
            json!({
                "out_dir": path_str(&not_cycles_dir),
                "frames": [1, 2],
                "width": 256,
                "height": 256,
                "samples": 1,
                "engine": "BLENDER_EEVEE",
            }),
            prop,
        ),
        "not_cycles",
        prop,
    );
    assert!(
        err.message.contains("only Cycles renders are distributed"),
        "{prop}: not_cycles message: {err:?}"
    );
    assert!(
        err.fix_hint.unwrap_or_default().contains("CYCLES"),
        "{prop}: not_cycles hint"
    );
    assert!(
        !not_cycles_dir.exists(),
        "{prop}: preflight created out_dir"
    );

    let single_dir = home.sb.path("pf-single-frame");
    let err = expect_preflight_refusal(
        preflight(
            &mut client,
            json!({
                "out_dir": path_str(&single_dir),
                "frames": [1],
                "width": 256,
                "height": 256,
                "samples": 1,
                "engine": "CYCLES",
            }),
            prop,
        ),
        "single_frame",
        prop,
    );
    assert!(
        err.message.contains("one-frame"),
        "{prop}: single_frame message: {err:?}"
    );
    assert!(!single_dir.exists(), "{prop}: preflight created out_dir");

    let small_dir = home.sb.path("pf-small");
    let err = expect_preflight_refusal(
        preflight(
            &mut client,
            json!({
                "out_dir": path_str(&small_dir),
                "frames": [1, 2],
                "width": 64,
                "height": 64,
                "samples": 1,
                "engine": "CYCLES",
            }),
            prop,
        ),
        "small",
        prop,
    );
    assert!(
        err.message.contains("small renders stay local"),
        "{prop}: small message: {err:?}"
    );
    assert!(!small_dir.exists(), "{prop}: preflight created out_dir");

    let gpu_dir = home.sb.path("pf-cloud-gpu");
    let err = expect_preflight_refusal(
        preflight(
            &mut client,
            json!({
                "out_dir": path_str(&gpu_dir),
                "frames": [1, 2],
                "width": 256,
                "height": 256,
                "samples": 1,
                "engine": "CYCLES",
                "_cloud_require_gpu": true,
            }),
            prop,
        ),
        "cpu_only_device",
        prop,
    );
    assert_eq!(
        err.message,
        "Farm preflight refused render (cpu_only_device): cloud GPU preset requires Cycles GPU, but this scene resolves to CPU",
        "{prop}: cpu_only_device message"
    );
    assert!(
        err.fix_hint.unwrap_or_default().contains("--device GPU"),
        "{prop}: cpu_only_device hint"
    );
    assert!(!gpu_dir.exists(), "{prop}: preflight created out_dir");

    let blocker = home.sb.write_file("pf-outdir-file", b"not-a-directory")?;
    let reply = preflight(
        &mut client,
        json!({
            "out_dir": path_str(&blocker),
            "frames": [1, 2],
            "width": 256,
            "height": 256,
            "samples": 1,
            "engine": "CYCLES",
        }),
        prop,
    );
    let body = reply
        .error
        .unwrap_or_else(|| panic!("{prop}: non-directory out_dir must be refused"));
    assert_eq!(body.code, ErrorCode::ValidationError, "{prop}: {body:?}");
    assert!(
        body.message.contains("not a directory"),
        "{prop}: non-directory out_dir message: {body:?}"
    );
    assert!(
        body.fix_hint
            .as_deref()
            .is_some_and(|hint| !hint.is_empty()),
        "{prop}: non-directory out_dir hint"
    );

    let reset = home
        .sb
        .run_blood("film", NO_CAMERA_SCRIPT, &["--no-qa", "--reset"])?;
    reset.assert_ok(prop);
    let nocam_dir = home.sb.path("pf-missing-camera");
    let err = expect_preflight_refusal(
        preflight(
            &mut client,
            json!({
                "out_dir": path_str(&nocam_dir),
                "frames": [1, 2],
                "width": 256,
                "height": 256,
                "samples": 1,
                "engine": "CYCLES",
            }),
            prop,
        ),
        "missing_camera",
        prop,
    );
    assert_eq!(
        err.message, "Farm preflight refused render (missing_camera): scene has no active camera",
        "{prop}: missing_camera message"
    );
    assert_eq!(
        err.fix_hint.as_deref(),
        Some("Set scene.camera before rendering on the farm."),
        "{prop}: missing_camera hint"
    );
    assert!(!nocam_dir.exists(), "{prop}: preflight created out_dir");
    let restore = home
        .sb
        .run_blood("film", SCENE_SCRIPT, &["--no-qa", "--reset"])?;
    restore.assert_ok(prop);

    let mut case = 0u32;
    bb_property(
        "P-BB-23D-05-PF",
        6,
        gens::tuple((
            gens::u32_range(1..=3),
            gens::u32_range(16..=200),
            gens::u32_range(16..=200),
            gens::constant_from(vec!["CYCLES", "BLENDER_EEVEE"]),
            gens::bool(),
            gens::bool(),
        )),
        |_cx, (n, w, h, engine, cloud_only, require_gpu)| {
            let frames: Vec<i32> = (1..=i32::try_from(n).expect("frame count")).collect();
            let out_dir = home.sb.path(format!("pf-{case}"));
            case += 1;
            let expected_reason = if !cloud_only && frames.len() < 2 {
                Some("single_frame")
            } else if engine != "CYCLES" {
                Some("not_cycles")
            } else if !cloud_only && require_gpu {
                Some("cpu_only_device")
            } else if !cloud_only && u64::from(w) * u64::from(h) < 16_384 {
                Some("small")
            } else {
                None
            };
            let reply = preflight(
                &mut client,
                json!({
                    "out_dir": path_str(&out_dir),
                    "frames": frames.clone(),
                    "width": w,
                    "height": h,
                    "percentage": 100,
                    "samples": 1,
                    "engine": engine,
                    "_cloud_only": cloud_only,
                    "_cloud_require_gpu": require_gpu,
                }),
                "P-BB-23D-05-PF",
            );
            if let Some(reason) = expected_reason {
                let err = expect_preflight_refusal(reply, reason, "P-BB-23D-05-PF");
                match reason {
                    "single_frame" => assert!(
                        err.message.contains("one-frame"),
                        "P-BB-23D-05-PF: single_frame message: {err:?}"
                    ),
                    "not_cycles" => assert!(
                        err.message.contains("only Cycles renders are distributed"),
                        "P-BB-23D-05-PF: not_cycles message: {err:?}"
                    ),
                    "cpu_only_device" => assert_eq!(
                        err.message,
                        "Farm preflight refused render (cpu_only_device): cloud GPU preset requires Cycles GPU, but this scene resolves to CPU",
                        "P-BB-23D-05-PF: cpu_only_device message"
                    ),
                    "small" => assert!(
                        err.message.contains("small renders stay local"),
                        "P-BB-23D-05-PF: small message: {err:?}"
                    ),
                    other => panic!("P-BB-23D-05-PF: unexpected expected reason {other}"),
                }
            } else {
                let result = reply
                    .expect_ok("P-BB-23D-05-PF")
                    .unwrap_or_else(|e| panic!("P-BB-23D-05-PF: eligible preflight: {e}"));
                assert_eq!(result["eligible"], json!(true), "P-BB-23D-05-PF: {result}");
                assert_eq!(
                    result["frame_count"].as_u64(),
                    Some(frames.len() as u64),
                    "P-BB-23D-05-PF: {result}"
                );
                assert_eq!(
                    result["local_device"].as_str(),
                    Some("CPU"),
                    "P-BB-23D-05-PF: {result}"
                );
                assert!(
                    result["estimated_local_render_s"]
                        .as_f64()
                        .is_some_and(|s| s > 0.0),
                    "P-BB-23D-05-PF: {result}"
                );
            }
            assert!(
                !out_dir.exists(),
                "P-BB-23D-05-PF: preflight created out_dir {}",
                out_dir.display()
            );
        },
    )
    .check();

    let jobs = client
        .call("job.list", json!({"limit": 100}))
        .unwrap_or_else(|e| panic!("{prop}: job.list call: {e}"))
        .expect_ok(prop)
        .unwrap_or_else(|e| panic!("{prop}: job.list result: {e}"));
    assert_eq!(
        jobs["count"].as_u64(),
        Some(0),
        "{prop}: preflight created background jobs: {jobs}"
    );
    assert!(
        jobs["jobs"].as_array().is_some_and(Vec::is_empty),
        "{prop}: preflight created background jobs: {jobs}"
    );

    let seen_jobs = farm_job_ids(home);
    let pinned_not_cycles_dir = home.sb.path("pf-pinned-not-cycles");
    let out = home
        .sb
        .ba_json(
            "film",
            "render.sequence",
            &json!({
                "out_dir": path_str(&pinned_not_cycles_dir),
                "frames": [1, 2],
                "width": 128,
                "height": 128,
                "samples": 1,
                "engine": "BLENDER_EEVEE",
                "worker": wid0,
                "farm_calibration": "off",
            }),
        )
        .unwrap_or_else(|e| panic!("{prop}: pinned not_cycles: {e:#}"));
    let env = err_envelope_code(&out, prop, "INVALID_STATE", 5);
    assert_eq!(
        err_reason(&env, prop),
        "not_cycles",
        "{prop}: pinned not_cycles: {env}"
    );
    assert_hint(&env, prop);
    assert!(
        dir_entries(&pinned_not_cycles_dir).is_empty(),
        "{prop}: pinned not_cycles wrote files"
    );
    assert_eq!(
        farm_job_ids(home),
        seen_jobs,
        "{prop}: pinned not_cycles created a farm job"
    );

    let pinned_ok_dir = home.sb.path("pf-pinned-single-small");
    let seen_pin = farm_job_ids(home);
    let out = home
        .sb
        .ba_json(
            "film",
            "render.sequence",
            &json!({
                "out_dir": path_str(&pinned_ok_dir),
                "frames": [1],
                "width": 64,
                "height": 48,
                "samples": 1,
                "engine": "CYCLES",
                "device": "CPU",
                "worker": wid0,
                "farm_calibration": "off",
            }),
        )
        .unwrap_or_else(|e| panic!("{prop}: pinned single/small sequence: {e:#}"));
    let result = ok_json(&out, prop);
    assert_eq!(
        result["frames_rendered"].as_u64(),
        Some(1),
        "{prop}: {result}"
    );
    assert_eq!(result["frame_count"].as_u64(), Some(1), "{prop}: {result}");
    assert_eq!(result["device"].as_str(), Some("CPU"), "{prop}: {result}");
    assert_eq!(
        result["resolution"],
        json!([64, 48, 100]),
        "{prop}: {result}"
    );
    let expected_names = vec!["frame_0001.png".to_owned()];
    wait_until(
        Duration::from_secs(30),
        Duration::from_millis(50),
        "pinned single-frame frame published",
        || dir_entries(&pinned_ok_dir) == expected_names,
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}"));
    assert_files(&pinned_ok_dir, &expected_names, prop);
    check_png(&pinned_ok_dir.join("frame_0001.png"), 64, 48, prop);
    let job = wait_new_complete_job(home, "film", &seen_pin, Duration::from_secs(30), prop);
    assert_eq!(job["total"].as_u64(), Some(1), "{prop}: {job}");
    assert_eq!(job["verified"].as_u64(), Some(1), "{prop}: {job}");
    assert_eq!(job["home_frames"].as_u64(), Some(0), "{prop}: {job}");
    assert!(
        job["lanes"].as_array().is_some_and(|lanes| {
            lanes
                .iter()
                .any(|lane| lane["id"] == json!(wid0) && lane["verified"] == json!(1))
        }),
        "{prop}: pinned single-frame lane missing: {job}"
    );
    Ok(())
}

/// P-BB-23D-05: --cloud-only refuses without --provider/--invite, with bogus,
/// revoked, or expired invites, and when a cloud-only request id reaches the
/// daemon without a valid permit, with zero Home/LAN Cycles invocations and
/// zero output frames.
#[test]
fn p_bb_23d_05_cloud_only_refuses_without_local_or_lan_fallback() -> Result<()> {
    let prop = "P-BB-23D-05-CLOUDONLY";
    let Some(real) = require_cycles(prop) else {
        return Ok(());
    };
    require_blood(prop);
    let slow = SlowCyclesRuntime::new(&real, 0.0, "t23d05-cloud")?;
    let cluster = FarmCluster::with_config(
        "t23d05-cloud",
        1,
        json!({"loopback": true, "device": "CPU"}),
        Some(slow.bins.clone()),
    )?;
    cluster.pair_all("film", BOOT_WAIT)?;
    install_scene(&cluster.home.sb, "film", prop, SCENE_SCRIPT);
    let home = &cluster.home;
    let w0 = &cluster.workers[0];
    let wid0 = cluster.worker_ids[0].clone();
    clear_node_cycles_invocations(&home.sb);
    clear_node_cycles_invocations(&w0.sb);
    let seen_jobs = farm_job_ids(home);

    let no_provider_dir = home.sb.path("cloud-no-provider");
    let args = cloud_only_args(&no_provider_dir);
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    let out = home.sb.ba_session("film", &refs)?;
    let env = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
    let msg = env
        .pointer("/error/message")
        .and_then(Value::as_str)
        .unwrap_or("");
    assert!(
        msg.contains("refusing to render locally"),
        "{prop}: no-provider cloud-only refusal: {env}"
    );
    assert!(
        dir_entries(&no_provider_dir).is_empty(),
        "{prop}: no-provider cloud-only wrote files"
    );

    let bogus_id = "ab".repeat(16);
    let bogus_dir = home.sb.path("cloud-bogus-invite");
    let mut args = cloud_only_args(&bogus_dir);
    args.extend(["--invite".to_owned(), bogus_id.clone()]);
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    let out = home.sb.ba_session("film", &refs)?;
    let env = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
    let msg = env
        .pointer("/error/message")
        .and_then(Value::as_str)
        .unwrap_or("");
    assert!(
        msg.contains("all cloud workers disappeared") && msg.contains("state=gone"),
        "{prop}: bogus invite refusal: {env}"
    );
    assert!(
        dir_entries(&bogus_dir).is_empty(),
        "{prop}: bogus invite cloud-only wrote files"
    );

    let (revoked_id, _token) = invite_cloud(home, "film", 60, prop);
    let rev = home.sb.ba(&["worker", "revoke", &revoked_id])?;
    rev.assert_ok(prop);
    assert_eq!(rev.stdout.trim(), format!("revoked {revoked_id}"));
    wait_until(
        Duration::from_secs(10),
        Duration::from_millis(50),
        "revoked invite gone",
        || {
            let inspect = admin_cmd(&home.sb, &["inspect", &revoked_id]);
            inspect.success() && inspect.stdout.trim() == "gone"
        },
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}"));
    let revoked_dir = home.sb.path("cloud-revoked-invite");
    let mut args = cloud_only_args(&revoked_dir);
    args.extend(["--invite".to_owned(), revoked_id.clone()]);
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    let out = home.sb.ba_session("film", &refs)?;
    let env = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
    let msg = env
        .pointer("/error/message")
        .and_then(Value::as_str)
        .unwrap_or("");
    assert!(
        msg.contains("all cloud workers disappeared") && msg.contains("state=gone"),
        "{prop}: revoked invite refusal: {env}"
    );
    assert!(
        dir_entries(&revoked_dir).is_empty(),
        "{prop}: revoked invite cloud-only wrote files"
    );

    let (expired_id, _token) = invite_cloud(home, "film", 1, prop);
    wait_until(
        Duration::from_secs(10),
        Duration::from_millis(50),
        "expired invite gone",
        || {
            let inspect = admin_cmd(&home.sb, &["inspect", &expired_id]);
            inspect.success() && inspect.stdout.trim() == "gone"
        },
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}"));
    let expired_dir = home.sb.path("cloud-expired-invite");
    let mut args = cloud_only_args(&expired_dir);
    args.extend(["--invite".to_owned(), expired_id.clone()]);
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    let out = home.sb.ba_session("film", &refs)?;
    let env = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
    let msg = env
        .pointer("/error/message")
        .and_then(Value::as_str)
        .unwrap_or("");
    assert!(
        msg.contains("all cloud workers disappeared") && msg.contains("state=gone"),
        "{prop}: expired invite refusal: {env}"
    );
    assert!(
        dir_entries(&expired_dir).is_empty(),
        "{prop}: expired invite cloud-only wrote files"
    );

    let rec = home
        .sb
        .session_record("film")
        .unwrap_or_else(|| panic!("{prop}: missing film session record"));
    let mut client = Client::connect(&rec.socket_path, Some(rec.token.clone()))
        .unwrap_or_else(|e| panic!("{prop}: connect session socket: {e}"));
    let raw_dir = home.sb.path("cloud-raw-no-permit");
    let no_permit = "ab".repeat(16);
    let frame = json!({
        "id": format!("cloud-only:{no_permit}"),
        "cmd": "render.sequence",
        "params": {
            "out_dir": path_str(&raw_dir),
            "frames": [1, 2],
            "width": 128,
            "height": 128,
            "samples": 1,
            "engine": "CYCLES",
        },
        "token": json!(rec.token),
        "protocol": PROTOCOL_VERSION,
    });
    let reply = client
        .call_raw(&frame)
        .unwrap_or_else(|e| panic!("{prop}: raw cloud-only call: {e}"))
        .unwrap_or_else(|| panic!("{prop}: raw cloud-only call closed without reply"));
    assert_eq!(
        reply["ok"],
        json!(false),
        "{prop}: raw cloud-only reply: {reply}"
    );
    assert_eq!(
        reply.pointer("/error/code").and_then(Value::as_str),
        Some("INVALID_STATE"),
        "{prop}: raw cloud-only reply: {reply}"
    );
    let expected_msg =
        "cloud-only render refused: cloud permit is missing, expired, or already consumed";
    assert_eq!(
        reply.pointer("/error/message").and_then(Value::as_str),
        Some(expected_msg),
        "{prop}: raw cloud-only reply: {reply}"
    );
    assert_eq!(
        reply.pointer("/error/fix_hint").and_then(Value::as_str),
        Some("Retry the cloud render to obtain a fresh permit."),
        "{prop}: raw cloud-only reply: {reply}"
    );
    assert_eq!(
        reply
            .pointer("/error/details/reason")
            .and_then(Value::as_str),
        Some("invalid_permit"),
        "{prop}: raw cloud-only reply: {reply}"
    );
    assert_eq!(
        reply
            .pointer("/error/details/detail")
            .and_then(Value::as_str),
        Some(expected_msg),
        "{prop}: raw cloud-only reply: {reply}"
    );
    assert!(
        dir_entries(&raw_dir).is_empty(),
        "{prop}: raw cloud-only refusal wrote files"
    );

    assert_eq!(
        farm_job_ids(home),
        seen_jobs,
        "{prop}: cloud-only refusals created farm jobs"
    );
    assert_eq!(
        node_cycles_invocations(&home.sb),
        0,
        "{prop}: cloud-only refusal invoked Home Cycles worker"
    );
    assert_eq!(
        node_cycles_invocations(&w0.sb),
        0,
        "{prop}: cloud-only refusal invoked LAN worker Cycles worker"
    );
    let st = home.status()?;
    let worker = farm_worker(&st, &wid0).unwrap_or_else(|| panic!("{prop}: worker missing: {st}"));
    assert_eq!(
        worker["state"].as_str(),
        Some("idle"),
        "{prop}: LAN worker must remain idle: {worker}"
    );
    assert_eq!(
        worker["cycles"].as_str(),
        Some("CPU"),
        "{prop}: LAN worker backend: {worker}"
    );
    assert!(
        worker["leased"].as_array().is_some_and(Vec::is_empty),
        "{prop}: LAN worker must never be leased: {worker}"
    );
    Ok(())
}

/// P-BB-23D-05: injected remote Cycles failure surfaces a non-empty diagnostic
/// error in bounded time with zero Home/LAN frames; clearing the fault lets the
/// worker recover and render valid PNGs. A tiny max_scene_bytes worker policy
/// refuses oversized scene offers as worker_quota without hanging.
#[test]
fn p_bb_23d_05_remote_worker_render_failure_surfaces_cleanly_and_recovers() -> Result<()> {
    let prop = "P-BB-23D-05-FAIL";
    let Some(real) = require_cycles(prop) else {
        return Ok(());
    };
    require_blood(prop);
    let slow = SlowCyclesRuntime::new(&real, 0.0, "t23d05-fail")?;
    let cluster = FarmCluster::with_config(
        "t23d05-fail",
        1,
        json!({"loopback": true, "device": "CPU"}),
        Some(slow.bins.clone()),
    )?;
    cluster.pair_all("film", BOOT_WAIT)?;
    install_scene(&cluster.home.sb, "film", prop, SCENE_SCRIPT);
    let home = &cluster.home;
    let w0 = &cluster.workers[0];
    let wid0 = cluster.worker_ids[0].clone();
    clear_node_cycles_invocations(&home.sb);
    clear_node_cycles_invocations(&w0.sb);
    set_node_cycles_fail(&w0.sb, true);

    let fail_dir = home.sb.path("fail-out");
    let params = json!({
        "out_dir": path_str(&fail_dir),
        "frames": [1, 2],
        "width": 64,
        "height": 48,
        "samples": 1,
        "engine": "CYCLES",
        "device": "CPU",
        "worker": wid0,
        "farm_calibration": "off",
    });
    let cmd = bounded_render_sequence_cmd(&home.sb, "film", &params)?;
    let out = run_command(cmd, None, Duration::from_secs(30))
        .unwrap_or_else(|e| panic!("{prop}: injected failure render hung: {e:#}"));
    assert!(
        out.elapsed < Duration::from_secs(30),
        "{prop}: injected failure render exceeded bounded time: {:?}",
        out.elapsed
    );
    let env = err_envelope_code(&out, prop, "INVALID_STATE", 5);
    assert_eq!(
        err_reason(&env, prop),
        "worker_render_failed",
        "{prop}: injected worker failure: {env}"
    );
    assert_eq!(
        env.pointer("/error/details/worker").and_then(Value::as_str),
        Some(wid0.as_str()),
        "{prop}: injected worker failure worker: {env}"
    );
    let error_code = env
        .pointer("/error/details/error_code")
        .and_then(Value::as_str)
        .unwrap_or("");
    assert!(
        !error_code.is_empty(),
        "{prop}: missing error_code diagnostic: {env}"
    );
    let detail = env
        .pointer("/error/details/detail")
        .and_then(Value::as_str)
        .unwrap_or("");
    assert!(
        !detail.is_empty(),
        "{prop}: missing diagnostic detail: {env}"
    );
    let message = env
        .pointer("/error/message")
        .and_then(Value::as_str)
        .unwrap_or("");
    assert!(
        !message.is_empty(),
        "{prop}: missing diagnostic message: {env}"
    );
    assert_hint(&env, prop);
    assert_no_pngs(&fail_dir, prop);
    assert_eq!(
        node_cycles_invocations(&home.sb),
        0,
        "{prop}: pinned failure rendered on Home"
    );
    let fail_invocations = node_cycles_invocations(&w0.sb);
    assert!(
        fail_invocations >= 1,
        "{prop}: injected Cycles worker was never invoked"
    );

    set_node_cycles_fail(&w0.sb, false);
    wait_worker_idle(home, &wid0, Duration::from_secs(30), prop);
    clear_node_cycles_invocations(&w0.sb);
    let recover_dir = home.sb.path("recover-out");
    let frames = vec![1, 2];
    let seen = farm_job_ids(home);
    let params = json!({
        "out_dir": path_str(&recover_dir),
        "frames": frames.clone(),
        "width": 64,
        "height": 48,
        "samples": 1,
        "engine": "CYCLES",
        "device": "CPU",
        "worker": wid0,
        "farm_calibration": "off",
    });
    let out = home
        .sb
        .ba_json("film", "render.sequence", &params)
        .unwrap_or_else(|e| panic!("{prop}: recovery render: {e:#}"));
    let result = ok_json(&out, prop);
    assert_eq!(
        result["frames_rendered"].as_u64(),
        Some(2),
        "{prop}: recovery result: {result}"
    );
    assert_eq!(
        result["device"].as_str(),
        Some("CPU"),
        "{prop}: recovery result: {result}"
    );
    let expected_names = frame_names(&frames, "png");
    wait_until(
        Duration::from_secs(30),
        Duration::from_millis(50),
        "recovered frames published",
        || dir_entries(&recover_dir) == expected_names,
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}"));
    assert_files(&recover_dir, &expected_names, prop);
    for frame in &frames {
        check_png(
            &recover_dir.join(format!("frame_{frame:04}.png")),
            64,
            48,
            prop,
        );
    }
    let job = wait_new_complete_job(home, "film", &seen, Duration::from_secs(30), prop);
    assert_eq!(job["total"].as_u64(), Some(2), "{prop}: {job}");
    assert_eq!(job["verified"].as_u64(), Some(2), "{prop}: {job}");
    assert_eq!(job["home_frames"].as_u64(), Some(0), "{prop}: {job}");
    assert!(
        job["lanes"].as_array().is_some_and(|lanes| {
            lanes
                .iter()
                .any(|lane| lane["id"] == json!(wid0) && lane["verified"] == json!(2))
        }),
        "{prop}: recovered worker lane missing: {job}"
    );
    assert!(
        node_cycles_invocations(&w0.sb) >= 1,
        "{prop}: recovered render never invoked worker Cycles worker"
    );
    assert_eq!(
        node_cycles_invocations(&home.sb),
        0,
        "{prop}: recovery rendered on Home"
    );

    let tiny = FarmNode::with_policy(
        "t23d05-fail",
        "tiny",
        &json!({"loopback": true, "device": "CPU", "max_scene_bytes": 1}),
        SandboxOpts {
            bins: Some(slow.bins.clone()),
            ..SandboxOpts::default()
        },
    )?;
    let tiny_id = tiny.id()?;
    let ticket = host_ticket(home, "film", &tiny_id);
    ticket.assert_ok(prop);
    let ticket_text = ticket.stdout.trim().to_owned();
    assert!(
        !ticket_text.is_empty(),
        "{prop}: tiny worker host ticket empty"
    );
    let joined = join_stdin(&tiny, &ticket_text);
    joined.assert_ok(prop);
    wait_worker_idle(home, &tiny_id, BOOT_WAIT, prop);
    clear_node_cycles_invocations(&tiny.sb);
    let quota_dir = home.sb.path("quota-out");
    let params = json!({
        "out_dir": path_str(&quota_dir),
        "frames": [1, 2],
        "width": 64,
        "height": 48,
        "samples": 1,
        "engine": "CYCLES",
        "device": "CPU",
        "worker": tiny_id,
        "farm_calibration": "off",
    });
    let cmd = bounded_render_sequence_cmd(&home.sb, "film", &params)?;
    let out = run_command(cmd, None, Duration::from_secs(30))
        .unwrap_or_else(|e| panic!("{prop}: worker_quota refusal hung: {e:#}"));
    let env = err_envelope_code(&out, prop, "INVALID_STATE", 5);
    assert_eq!(
        err_reason(&env, prop),
        "worker_quota",
        "{prop}: tiny max_scene_bytes refusal: {env}"
    );
    assert_eq!(
        env.pointer("/error/details/worker").and_then(Value::as_str),
        Some(tiny_id.as_str()),
        "{prop}: tiny quota worker: {env}"
    );
    assert_eq!(
        env.pointer("/error/details/available_bytes")
            .and_then(Value::as_u64),
        Some(1),
        "{prop}: tiny quota available_bytes: {env}"
    );
    let required = env
        .pointer("/error/details/required_bytes")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    assert!(
        required > 1,
        "{prop}: tiny quota required_bytes must exceed quota: {env}"
    );
    assert_hint(&env, prop);
    assert_no_pngs(&quota_dir, prop);
    assert_eq!(
        node_cycles_invocations(&tiny.sb),
        0,
        "{prop}: quota-refused worker invoked Cycles worker"
    );
    Ok(())
}

/// GPU-required work routes only to the GPU worker: a CPU-only worker pinned
/// with device GPU is refused with zero frames, the GPU worker renders valid
/// 128x128 PNGs with home_frames == 0, and an unpinned GPU sequence never
/// gives any frame to the CPU-only worker.
#[test]
#[ignore = "gpu"]
fn gpu_bb_23d_05_gpu_required_routes_only_to_metal_worker() -> Result<()> {
    let prop = "P-BB-23D-05-GPUROUTE";
    let Some(_) = require_cycles(prop) else {
        return Ok(());
    };
    require_gpu(prop);
    require_blood(prop);
    let home_policy = json!({"loopback": true, "device": "GPU"});
    let cpu_policy = json!({"loopback": true, "device": "CPU"});
    let gpu_policy = json!({"loopback": true, "device": "GPU"});
    let farm = GpuFarm::new(
        "t23d05-gpu",
        &home_policy,
        &[("w0", &cpu_policy, false), ("w1", &gpu_policy, true)],
    )?;
    farm.pair_all("gpu", Duration::from_secs(240))?;
    let home = &farm.home;
    let wid0 = farm.worker_ids[0].clone();
    let wid1 = farm.worker_ids[1].clone();
    let status = home
        .wait_status(Duration::from_secs(60), "CPU and GPU workers idle", |st| {
            farm_worker(st, &wid0)
                .is_some_and(|w| w["state"] == json!("idle") && w["cycles"] == json!("CPU"))
                && farm_worker(st, &wid1)
                    .is_some_and(|w| w["state"] == json!("idle") && w["cycles"] != json!("CPU"))
        })
        .unwrap_or_else(|e| panic!("{prop}: {e:#}\n{}", home.dump_logs()));
    let w1_cycles = farm_worker(&status, &wid1)
        .and_then(|w| w["cycles"].as_str())
        .unwrap_or("")
        .to_owned();
    assert!(
        !w1_cycles.is_empty() && w1_cycles != "CPU",
        "{prop}: GPU worker backend missing: {status}"
    );
    install_scene(&home.sb, "gpu", prop, SCENE_SCRIPT);

    let seen_jobs = farm_job_ids(home);
    let cpu_png = home.sb.path("cpu-gpu-refused.png");
    let out = home.sb.ba_json(
        "gpu",
        "render.frame",
        &json!({
            "path": path_str(&cpu_png),
            "frame": 0,
            "width": 64,
            "height": 48,
            "samples": 1,
            "engine": "CYCLES",
            "device": "GPU",
            "worker": wid0,
            "attach": "none",
        }),
    )?;
    let env = err_envelope_code(&out, prop, "INVALID_STATE", 5);
    let reason = err_reason(&env, prop);
    assert!(
        matches!(reason, "no_compatible_worker" | "worker_unavailable"),
        "{prop}: GPU-required frame pinned to CPU worker must refuse: {env}"
    );
    assert_hint(&env, prop);
    assert!(
        !cpu_png.exists(),
        "{prop}: GPU-required frame wrote output on CPU worker refusal"
    );
    assert_eq!(
        farm_job_ids(home),
        seen_jobs,
        "{prop}: CPU-worker GPU refusal created a farm job"
    );
    let st = home.status()?;
    let cpu_row =
        farm_worker(&st, &wid0).unwrap_or_else(|| panic!("{prop}: CPU worker missing: {st}"));
    assert_eq!(
        cpu_row["state"].as_str(),
        Some("idle"),
        "{prop}: CPU worker state: {cpu_row}"
    );
    assert_eq!(
        cpu_row["cycles"].as_str(),
        Some("CPU"),
        "{prop}: CPU worker backend: {cpu_row}"
    );
    assert!(
        cpu_row["leased"].as_array().is_some_and(Vec::is_empty),
        "{prop}: CPU worker leased frames: {cpu_row}"
    );

    let pinned_dir = home.sb.path("gpu-pinned");
    let frames = vec![0, 1];
    let seen = farm_job_ids(home);
    let params = json!({
        "out_dir": path_str(&pinned_dir),
        "frames": frames.clone(),
        "width": 128,
        "height": 128,
        "samples": 1,
        "engine": "CYCLES",
        "device": "GPU",
        "worker": wid1,
        "farm_calibration": "off",
    });
    let cmd = bounded_render_sequence_cmd(&home.sb, "gpu", &params)?;
    let out = run_command(cmd, None, Duration::from_secs(300))
        .unwrap_or_else(|e| panic!("{prop}: pinned GPU worker render: {e:#}"));
    let result = ok_json(&out, prop);
    assert_eq!(
        result["frames_rendered"].as_u64(),
        Some(2),
        "{prop}: {result}"
    );
    assert_eq!(result["frame_count"].as_u64(), Some(2), "{prop}: {result}");
    assert_eq!(
        result["device"].as_str(),
        Some(w1_cycles.as_str()),
        "{prop}: pinned GPU result: {result}"
    );
    assert_eq!(
        result["resolution"],
        json!([128, 128, 100]),
        "{prop}: {result}"
    );
    let expected_names = frame_names(&frames, "png");
    wait_until(
        Duration::from_secs(60),
        Duration::from_millis(50),
        "pinned GPU frames published",
        || dir_entries(&pinned_dir) == expected_names,
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}"));
    assert_files(&pinned_dir, &expected_names, prop);
    for frame in &frames {
        check_png(
            &pinned_dir.join(format!("frame_{frame:04}.png")),
            128,
            128,
            prop,
        );
    }
    let job = wait_new_complete_job(home, "gpu", &seen, Duration::from_secs(300), prop);
    assert_eq!(job["total"].as_u64(), Some(2), "{prop}: {job}");
    assert_eq!(job["verified"].as_u64(), Some(2), "{prop}: {job}");
    assert_eq!(job["home_frames"].as_u64(), Some(0), "{prop}: {job}");
    let lanes = job["lanes"].as_array().cloned().unwrap_or_default();
    assert!(
        lanes.iter().all(|lane| lane["id"] == json!(wid1)),
        "{prop}: pinned GPU lanes: {job}"
    );
    assert!(
        lanes.iter().any(|lane| lane["verified"] == json!(2)),
        "{prop}: pinned GPU verified lane: {job}"
    );

    let auto_dir = home.sb.path("gpu-auto");
    let frames = vec![0, 1, 2, 3];
    let seen = farm_job_ids(home);
    let params = json!({
        "out_dir": path_str(&auto_dir),
        "frames": frames.clone(),
        "width": 128,
        "height": 128,
        "samples": 1,
        "engine": "CYCLES",
        "device": "GPU",
        "farm_calibration": "off",
    });
    let cmd = bounded_render_sequence_cmd(&home.sb, "gpu", &params)?;
    let out = run_command(cmd, None, Duration::from_secs(300))
        .unwrap_or_else(|e| panic!("{prop}: unpinned GPU sequence: {e:#}"));
    let result = ok_json(&out, prop);
    assert_eq!(
        result["frames_rendered"].as_u64(),
        Some(4),
        "{prop}: {result}"
    );
    assert_eq!(result["frame_count"].as_u64(), Some(4), "{prop}: {result}");
    let device = result["device"].as_str().unwrap_or("");
    assert!(
        !device.is_empty() && device != "CPU",
        "{prop}: unpinned GPU result fell back to CPU: {result}"
    );
    let expected_names = frame_names(&frames, "png");
    wait_until(
        Duration::from_secs(60),
        Duration::from_millis(50),
        "unpinned GPU frames published",
        || dir_entries(&auto_dir) == expected_names,
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}"));
    assert_files(&auto_dir, &expected_names, prop);
    for frame in &frames {
        check_png(
            &auto_dir.join(format!("frame_{frame:04}.png")),
            128,
            128,
            prop,
        );
    }
    let job = wait_new_complete_job(home, "gpu", &seen, Duration::from_secs(300), prop);
    assert_eq!(job["total"].as_u64(), Some(4), "{prop}: {job}");
    assert_eq!(job["verified"].as_u64(), Some(4), "{prop}: {job}");
    let lanes = job["lanes"].as_array().cloned().unwrap_or_default();
    let w0_verified: u64 = lanes
        .iter()
        .filter(|lane| lane["id"] == json!(wid0))
        .map(|lane| lane["verified"].as_u64().unwrap_or(0))
        .sum();
    assert_eq!(
        w0_verified, 0,
        "{prop}: CPU-only worker verified GPU frames: {job}"
    );
    assert!(
        lanes
            .iter()
            .all(|lane| lane["id"] != json!(wid0) || lane["verified"] == json!(0)),
        "{prop}: CPU-only worker lane in GPU sequence: {job}"
    );
    let home_frames = job["home_frames"].as_u64().unwrap_or(0);
    let lane_sum: u64 = lanes
        .iter()
        .map(|lane| lane["verified"].as_u64().unwrap_or(0))
        .sum();
    assert_eq!(home_frames + lane_sum, 4, "{prop}: {job}");
    let st = home.status()?;
    let cpu_row =
        farm_worker(&st, &wid0).unwrap_or_else(|| panic!("{prop}: CPU worker missing: {st}"));
    assert_eq!(
        cpu_row["state"].as_str(),
        Some("idle"),
        "{prop}: CPU worker state: {cpu_row}"
    );
    assert_eq!(
        cpu_row["cycles"].as_str(),
        Some("CPU"),
        "{prop}: CPU worker backend: {cpu_row}"
    );
    assert!(
        cpu_row["leased"].as_array().is_some_and(Vec::is_empty),
        "{prop}: CPU worker leased frames: {cpu_row}"
    );
    Ok(())
}
