//! T25-deep cloud-mock tests (p04): create/delete HTTP fault matrices,
//! orphan pods and the null-id reservation wedge, delete confirmation and
//! idempotent retry, no-join and mid-render pod death, preflight refusal
//! before provider create, and a cleanup fault-sequence property test.
//!
//! Loopback provider stand-in only; zero real cloud calls.

use crate::farm_deep_common::cloud_mock::*;
use crate::farm_deep_common::*;
use anyhow::Result;
use ba_tear_bb::mock_http::{HttpAction, HttpResponse};
use ba_tear_bb::oracles::read_image;
use ba_tear_bb::{
    CmdOut, Sandbox, assert_no_legacy_ba_code, bb_property, require_blood, require_cloud_mock,
    require_cycles, run_command, wait_until,
};
use serde_json::{Value, json};
use std::fs;
use std::os::unix::fs::{OpenOptionsExt, symlink};
use std::path::Path;
use std::time::{Duration, Instant};
use tear_pbt::prelude::*;

const GPU_SKU: &str = "NVIDIA GeForce RTX 5090";
const BUDGET_MICRO: u64 = 2_583_334;

const RENDER_SCENE_BLOOD: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    s.sky(0.08, 0.12, 0.18)?
    let mat = s.material("Mat", baku.pbr(0.8, 0.25, 0.2, 0.1, 0.4))?
    let _ = s.box("Cube", 1.2, 1.2, 1.2)?.at(0.0, 0.0, 0.6)?.mat(mat)?
    let _ = s.light(baku.area(160.0, 1.5).at(-2.0, -2.5, 3.0).look_at(0.0, 0.0, 0.6))?.hide_from_camera()?
    s.shot(baku.Shot {
        frame: 1u32,
        name: "Cam",
        camera: baku.camera(42.0).at(0.0, -4.5, 1.8).look_at(0.0, 0.0, 0.6),
    })?
    s.lint()?
}
"#;

#[derive(Clone, Copy, Debug)]
struct FaultPlan {
    pods: u8,
    list: u8,
    status: u8,
    delete: u8,
}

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
        "could not hold provider reaper lock {}",
        path.display()
    );
    file
}

fn ok_redacted(out: &CmdOut, prop: &str) -> Value {
    assert_redacted(out, prop);
    ok_json(out, prop)
}

fn err_redacted(out: &CmdOut, prop: &str) -> Value {
    assert_redacted(out, prop);
    err_envelope(out, prop)
}

fn status_checked(sb: &Sandbox, session: &str, provider: &str, prop: &str) -> Value {
    let out = sb
        .ba(&[
            "--session",
            session,
            "farm",
            "status",
            "--provider",
            provider,
        ])
        .expect("spawn farm status");
    ok_redacted(&out, prop)
}

fn ledger_rows(sb: &Sandbox) -> Vec<Value> {
    read_ledger(sb, "lab")
        .ok()
        .and_then(|ledger| ledger["instances"].as_array().cloned())
        .unwrap_or_default()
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

fn child_ok_json(child: &ChildGuard, prop: &str) -> Value {
    assert_child_clean(child, prop);
    let stdout = child.stdout_text();
    let value = last_json_value(&stdout).unwrap_or_else(|| {
        panic!(
            "{prop}: child stdout has no JSON result:\n{stdout}\nstderr:\n{}",
            child.stderr_text()
        )
    });
    assert_ne!(
        value["ok"], false,
        "{prop}: child reported failure: {value}"
    );
    value
}

fn wait_child_exit(
    child: &mut ChildGuard,
    timeout: Duration,
    prop: &str,
) -> std::process::ExitStatus {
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

fn raw_malformed_json() -> HttpAction {
    let body = br#"{"id":"mockpod0000099","name":"#;
    let head = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let mut bytes = head.into_bytes();
    bytes.extend_from_slice(body);
    HttpAction::Raw(bytes)
}

fn raw_truncated_json() -> HttpAction {
    let body = br#"{"id":"mockpod0000099","name":"#;
    let head = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len() + 64
    );
    let mut bytes = head.into_bytes();
    bytes.extend_from_slice(body);
    HttpAction::Raw(bytes)
}

fn fault_action(kind: u8) -> HttpAction {
    match kind {
        1 => HttpAction::Reply(
            HttpResponse::json(429, &json!({"detail": "too many requests"}))
                .with_header("Retry-After", "60"),
        ),
        2 => HttpAction::Reply(HttpResponse::json(
            500,
            &json!({"detail": "internal error"}),
        )),
        3 => HttpAction::Reply(HttpResponse::json(502, &json!({"detail": "bad gateway"}))),
        4 => raw_malformed_json(),
        5 => HttpAction::DropConnection,
        6 => HttpAction::Reply(HttpResponse::json(200, &Value::Null)),
        other => panic!("unknown fault kind {other}"),
    }
}

fn pod_invocations(mock: &CloudMock) -> Vec<usize> {
    let guard = mock.lock();
    guard
        .machines
        .iter()
        .filter(|machine| machine.exists)
        .filter_map(|machine| machine.pod.as_ref())
        .map(|pod| node_cycles_invocations(&pod.sb))
        .collect()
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

fn run_blood_in(
    sb: &Sandbox,
    session: &str,
    cwd: &Path,
    script_name: &str,
    script: &str,
    prop: &str,
) {
    let script_path = sb
        .write_file(script_name, script)
        .expect("write blood script");
    let mut cmd = sb.ba_cmd();
    cmd.current_dir(cwd)
        .arg("run")
        .arg(&script_path)
        .args(["--session", session, "--no-qa"]);
    let out = run_command(cmd, None, Duration::from_secs(120))
        .unwrap_or_else(|error| panic!("{prop}: spawn ba run: {error:#}"));
    out.assert_ok(prop);
    assert_redacted(&out, prop);
}

fn render_sequence_out(sb: &Sandbox, session: &str, out_dir: &Path) -> CmdOut {
    let out_s = path_str(out_dir);
    sb.ba_session(
        session,
        &[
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
            "2",
            "--samples",
            "1",
            "--out_dir",
            out_s.as_str(),
        ],
    )
    .expect("spawn render.sequence")
}

fn assert_preflight_refused(
    sb: &Sandbox,
    mock: &CloudMock,
    session: &str,
    out_dir: &Path,
    reason: &str,
    prop: &str,
) {
    let out = render_sequence_out(sb, session, out_dir);
    let err = err_redacted(&out, prop);
    assert_eq!(
        err["error"]["code"], "INVALID_STATE",
        "{prop} {reason}: {err}"
    );
    assert_eq!(
        err.pointer("/error/details/reason").and_then(Value::as_str),
        Some(reason),
        "{prop} {reason}: {err}"
    );
    let message = err
        .pointer("/error/message")
        .and_then(Value::as_str)
        .unwrap_or("");
    assert!(
        message.contains(reason),
        "{prop} {reason}: message lacks reason: {message}"
    );
    let entries = dir_entries(out_dir);
    assert!(
        entries.is_empty(),
        "{prop} {reason}: refused render wrote files {entries:?}"
    );
    let counts = mock.counts();
    assert_eq!(
        counts.requests, 0,
        "{prop} {reason}: preflight contacted the provider"
    );
    assert_eq!(
        counts.create_attempts, 0,
        "{prop} {reason}: provider create attempted before preflight"
    );
    assert_eq!(counts.creates, 0, "{prop} {reason}");
    assert_eq!(mock.active_owned_pods(), 0, "{prop} {reason}");
    let ledger = read_ledger(sb, "lab").expect("read ledger");
    assert_eq!(ledger["instances"], json!([]), "{prop} {reason}: {ledger}");
    assert_eq!(ledger["spent_micro"], 0, "{prop} {reason}: {ledger}");
    assert!(no_use_locks(sb), "{prop} {reason}: stray use lock");
}

/// Create refusal classification matrix: transient capacity 429 retries and
/// refuses fast without honoring Retry-After; non-capacity 429/503, 500/502,
/// malformed/truncated success bodies and dropped connections retain an
/// ambiguous reservation that explicit reconcile clears to an empty ledger.
#[test]
#[ignore = "cloud-mock"]
fn cloud_mock_bb_25d_04_create_fault_matrix_429_5xx_malformed_and_reset() -> Result<()> {
    let prop = "P-BB-25D-04-CREATE";
    let bins = require_cloud_mock(prop);
    let mock = CloudMock::new(Api::Runpod, bins.clone())?;
    let sb = new_cloud_home("t25d-04-create", &bins, &mock)?;
    let _reaper = hold_reaper_lock(&sb, "lab");
    let installed = install_lab(&sb, Api::Runpod, &["--max-instances", "2"], prop);
    assert_eq!(installed["installed"], "lab", "{prop}: {installed}");
    let budget = charge_micro(2_500_000, 3600);
    assert_eq!(budget, BUDGET_MICRO, "{prop}: reservation formula changed");

    // 429 with a capacity detail retries exactly 3 times and ignores Retry-After: 120.
    let retry_after = HttpResponse::json(429, &json!({"detail": "no available machines"}))
        .with_header("Retry-After", "120");
    for _ in 0..3 {
        mock.lock()
            .create_faults
            .push_back(CreateFault::BeforeCommit(HttpAction::Reply(
                retry_after.clone(),
            )));
    }
    let attempts_before = mock.counts().create_attempts;
    let started = Instant::now();
    let out = farm_up(&sb, "film", "lab", "rtx5090", 1, "60s", &[]);
    let elapsed = started.elapsed();
    let err = err_redacted(&out, prop);
    out.assert_exit(prop, 2);
    assert_eq!(err["error"]["code"], "VALIDATION_ERROR", "{prop}: {err}");
    let message = err
        .pointer("/error/message")
        .and_then(Value::as_str)
        .unwrap_or("");
    assert!(
        message.contains("provider refused create (HTTP 429)")
            && message.contains("no available machines"),
        "{prop}: capacity refusal wording: {message}"
    );
    assert_eq!(
        mock.counts().create_attempts - attempts_before,
        3,
        "{prop}: transient capacity refusal must retry 3 times"
    );
    assert!(
        elapsed < Duration::from_secs(10),
        "{prop}: Retry-After: 120 was honored (elapsed {elapsed:?})"
    );
    assert_eq!(mock.counts().creates, 0, "{prop}");
    assert_eq!(mock.active_owned_pods(), 0, "{prop}");
    let ledger = read_ledger(&sb, "lab")?;
    assert_eq!(ledger["instances"], json!([]), "{prop}: {ledger}");
    assert_eq!(ledger["spent_micro"], 0, "{prop}: {ledger}");
    let status = status_checked(&sb, "film", "lab", prop);
    assert_eq!(status["instances"], json!([]), "{prop}");
    assert_eq!(status["spent_micro"], 0, "{prop}");
    mock.assert_clean(prop);

    let check_ambiguous = |label: &str, fault: CreateFault, inner: &str| -> Result<()> {
        let ledger_before = read_ledger(&sb, "lab")?;
        let spent_before = ledger_before["spent_micro"].as_u64().unwrap_or(0);
        let attempts_before = mock.counts().create_attempts;
        let creates_before = mock.counts().creates;
        mock.lock().create_faults.push_back(fault);
        let out = farm_up(&sb, "film", "lab", "rtx5090", 1, "60s", &[]);
        let err = err_redacted(&out, prop);
        out.assert_exit(prop, 2);
        assert_eq!(
            err["error"]["code"], "VALIDATION_ERROR",
            "{prop} {label}: {err}"
        );
        let message = err
            .pointer("/error/message")
            .and_then(Value::as_str)
            .unwrap_or("");
        assert!(
            message.contains("reserved for reconciliation"),
            "{prop} {label}: expected ambiguous reservation, got {message}"
        );
        let _ = inner;
        assert_eq!(
            mock.counts().create_attempts - attempts_before,
            1,
            "{prop} {label}: ambiguous create must not retry"
        );
        assert_eq!(
            mock.counts().creates,
            creates_before,
            "{prop} {label}: pre-commit fault created a pod"
        );
        let ledger = read_ledger(&sb, "lab")?;
        let rows = ledger["instances"].as_array().cloned().unwrap_or_default();
        assert_eq!(
            rows.len(),
            1,
            "{prop} {label}: expected one retained reservation: {ledger}"
        );
        assert!(rows[0]["id"].is_null(), "{prop} {label}: {ledger}");
        assert_eq!(rows[0]["retiring"], true, "{prop} {label}: {ledger}");
        assert_eq!(
            rows[0]["reserved_micro"], budget,
            "{prop} {label}: {ledger}"
        );
        assert_eq!(
            ledger["spent_micro"].as_u64(),
            Some(spent_before),
            "{prop} {label}: premature debit: {ledger}"
        );
        let status = status_checked(&sb, "film", "lab", prop);
        assert_eq!(
            status["instances"], ledger["instances"],
            "{prop} {label}: status disagrees with ledger"
        );
        let rec = farm_reconcile(&sb, "film", "lab");
        let rec_json = ok_redacted(&rec, prop);
        assert_eq!(
            rec_json["instances"],
            json!([]),
            "{prop} {label}: {rec_json}"
        );
        assert!(
            rec_json["spent_micro"]
                .as_u64()
                .is_some_and(|spent| spent >= spent_before + budget),
            "{prop} {label}: settled below reservation: {rec_json}"
        );
        let counts = mock.counts();
        assert_eq!(
            counts.creates, creates_before,
            "{prop} {label}: reconcile created"
        );
        assert_eq!(
            counts.create_attempts - attempts_before,
            1,
            "{prop} {label}: reconcile re-sent create"
        );
        assert_eq!(mock.active_owned_pods(), 0, "{prop} {label}");
        assert!(no_use_locks(&sb), "{prop} {label}: orphan use lock");
        mock.assert_clean(prop);
        Ok(())
    };

    let non_capacity_429 = HttpResponse::json(429, &json!({"detail": "too many requests"}))
        .with_header("Retry-After", "120");
    check_ambiguous(
        "429-non-capacity",
        CreateFault::BeforeCommit(HttpAction::Reply(non_capacity_429)),
        "provider did not confirm creation",
    )?;
    check_ambiguous(
        "500",
        CreateFault::BeforeCommit(HttpAction::Reply(HttpResponse::json(
            500,
            &json!({"detail": "internal error"}),
        ))),
        "provider rejected the request",
    )?;
    check_ambiguous(
        "502",
        CreateFault::BeforeCommit(HttpAction::Reply(HttpResponse::json(
            502,
            &json!({"detail": "bad gateway"}),
        ))),
        "provider rejected the request",
    )?;
    check_ambiguous(
        "503-non-capacity",
        CreateFault::BeforeCommit(HttpAction::Reply(HttpResponse::json(
            503,
            &json!({"detail": "Service Unavailable"}),
        ))),
        "provider did not confirm creation",
    )?;
    check_ambiguous(
        "malformed-200",
        CreateFault::BeforeCommit(raw_malformed_json()),
        "invalid provider JSON",
    )?;
    check_ambiguous(
        "truncated-200",
        CreateFault::BeforeCommit(raw_truncated_json()),
        "",
    )?;
    check_ambiguous(
        "drop-connection",
        CreateFault::BeforeCommit(HttpAction::DropConnection),
        "provider connection failed",
    )?;
    Ok(())
}

/// Committed creates whose replies are dropped/502/malformed leave real hidden
/// orphan pods and null-id ledger reservations; a pre-commit drop leaves a
/// null-id wedge with no pod. Explicit reconcile discovers every owned pod by
/// tag, terminates all of them (including a duplicate tag match), clears the
/// wedge immediately without waiting out boot indexing, and never touches a
/// foreign pod.
#[test]
#[ignore = "cloud-mock"]
fn cloud_mock_bb_25d_04_orphan_pods_on_dropped_502_malformed_create_and_null_id_wedge() -> Result<()>
{
    let prop = "P-BB-25D-04-ORPHAN";
    let bins = require_cloud_mock(prop);
    let mock = CloudMock::new(Api::Runpod, bins.clone())?;
    let sb = new_cloud_home("t25d-04-orphans", &bins, &mock)?;
    let _reaper = hold_reaper_lock(&sb, "lab");
    let installed = install_lab(&sb, Api::Runpod, &["--max-instances", "8"], prop);
    assert_eq!(installed["installed"], "lab", "{prop}: {installed}");
    let budget = charge_micro(2_500_000, 3600);
    let foreign_id = "foreignpod0001";
    let foreign_tag = "ba-ffffffffffff-0011223344556677";
    mock.add_foreign_pod(foreign_id, foreign_tag, GPU_SKU);

    // A visible committed create with a 502 reply is recovered and terminated
    // during failed-lease cleanup, settling its full reservation.
    mock.lock()
        .create_faults
        .push_back(CreateFault::CommitThen(HttpAction::Reply(
            HttpResponse::json(502, &json!({"detail": "bad gateway"})),
        )));
    let up = farm_up(&sb, "film", "lab", "rtx5090", 1, "300s", &[]);
    let err = err_redacted(&up, prop);
    up.assert_exit(prop, 2);
    assert!(
        err.pointer("/error/message")
            .and_then(Value::as_str)
            .is_some_and(|message| message.contains("reserved for reconciliation")),
        "{prop}: visible orphan create error: {err}"
    );
    assert_eq!(mock.counts().creates, 1, "{prop}: visible orphan committed");
    assert_eq!(
        mock.counts().deletes,
        1,
        "{prop}: failed-lease cleanup must terminate the visible orphan"
    );
    let ledger = read_ledger(&sb, "lab")?;
    assert_eq!(
        ledger["instances"],
        json!([]),
        "{prop}: visible orphan reservation not settled: {ledger}"
    );
    assert!(
        ledger["spent_micro"]
            .as_u64()
            .is_some_and(|spent| spent >= budget),
        "{prop}: visible orphan settled below reservation: {ledger}"
    );
    assert_eq!(mock.active_owned_pods(), 0, "{prop}");
    assert!(
        mock.all_recorded_pids_dead(),
        "{prop}: visible orphan worker alive"
    );
    assert_eq!(mock.foreign_pods_alive(), 1, "{prop}");

    // Hidden committed creates with dropped, 502 and malformed replies each
    // retain an id:null retiring row and block subsequent `farm up` calls
    // (0 new creates) until reconciled; publishing reveals the orphan so
    // `farm reconcile` deletes it by tag (including a duplicate pod sharing
    // the same tag).
    let hidden_cases: [(&str, CreateFault, bool); 3] = [
        ("drop", CreateFault::CommitHiddenThen(HttpAction::DropConnection), false),
        (
            "502",
            CreateFault::CommitHiddenThen(HttpAction::Reply(HttpResponse::json(
                502,
                &json!({"detail": "bad gateway"}),
            ))),
            true,
        ),
        ("malformed", CreateFault::CommitHiddenThen(raw_malformed_json()), false),
    ];
    let mut expected_creates = 1usize;
    let mut expected_deletes = 1usize;
    let mut expected_settled = 1u64;
    for (label, fault, add_duplicate) in hidden_cases {
        mock.lock().create_faults.push_back(fault);
        let out = farm_up(&sb, "film", "lab", "rtx5090", 1, "300s", &[]);
        let err = err_redacted(&out, prop);
        out.assert_exit(prop, 2);
        let message = err
            .pointer("/error/message")
            .and_then(Value::as_str)
            .unwrap_or("");
        assert!(
            message.contains("reserved for reconciliation"),
            "{prop} {label}: {message}"
        );
        expected_creates += 1;
        assert_eq!(mock.counts().creates, expected_creates, "{prop} {label}");
        assert_eq!(mock.active_owned_pods(), 1, "{prop} {label}: hidden orphan");
        assert_eq!(mock.live_worker_pods(), 1, "{prop} {label}: live orphan worker");
        let ledger = read_ledger(&sb, "lab")?;
        let rows = ledger["instances"].as_array().cloned().unwrap_or_default();
        assert_eq!(rows.len(), 1, "{prop} {label}: expected id:null row: {ledger}");
        assert!(rows[0]["id"].is_null(), "{prop} {label}: {rows:?}");
        assert_eq!(rows[0]["retiring"], true, "{prop} {label}: {rows:?}");
        assert_eq!(rows[0]["reserved_micro"], budget, "{prop} {label}: {rows:?}");
        let tag = rows[0]["tag"].as_str().expect("orphan tag").to_owned();

        // While the hidden orphan is still unindexed, a new `farm up` refuses
        // to create another pod and retains the reservation.
        let attempts_before = mock.counts().create_attempts;
        let blocked = farm_up(&sb, "film", "lab", "rtx5090", 1, "300s", &[]);
        let blocked_err = err_redacted(&blocked, prop);
        blocked.assert_exit(prop, 2);
        assert!(
            blocked_err
                .pointer("/error/message")
                .and_then(Value::as_str)
                .is_some_and(|m| m.contains("reservations retained")),
            "{prop} {label}: expected retained reservation refusal: {blocked_err}"
        );
        assert_eq!(
            mock.counts().create_attempts,
            attempts_before,
            "{prop} {label}: blocked farm up must not call create"
        );

        // Publish hidden orphan (and optionally a duplicate pod sharing its tag).
        mock.publish_all_hidden();
        if add_duplicate {
            mock.add_orphan_row("mockpod0000099", &tag, GPU_SKU, false);
            expected_deletes += 1;
        }
        let rec = farm_reconcile(&sb, "film", "lab");
        let rec_json = ok_redacted(&rec, prop);
        assert_eq!(rec_json["instances"], json!([]), "{prop} {label}: {rec_json}");
        expected_deletes += 1;
        expected_settled += 1;
        assert_eq!(mock.counts().deletes, expected_deletes, "{prop} {label}");
        assert_eq!(mock.active_owned_pods(), 0, "{prop} {label}");
        assert!(mock.all_recorded_pids_dead(), "{prop} {label}");
    }

    // Also test multi-orphan batch + null-id wedge (retiring row with no pod)
    // reconciled in a single `farm reconcile` call.
    mock.lock()
        .create_faults
        .push_back(CreateFault::BeforeCommit(HttpAction::DropConnection));
    let out = farm_up(&sb, "film", "lab", "rtx5090", 1, "300s", &[]);
    let err = err_redacted(&out, prop);
    out.assert_exit(prop, 2);
    assert!(
        err.pointer("/error/message")
            .and_then(Value::as_str)
            .is_some_and(|m| m.contains("reserved for reconciliation")),
        "{prop}: wedge create error: {err}"
    );
    assert_eq!(
        mock.counts().creates,
        expected_creates,
        "{prop}: wedge must not create a pod"
    );
    let mut ledger = read_ledger(&sb, "lab")?;
    let pid = ledger["provider_id"].as_str().expect("provider_id").to_owned();
    let now = unix_now();
    let extra_tag_a = format!("ba-{pid}-aaaa000000000001");
    let extra_tag_b = format!("ba-{pid}-bbbb000000000002");
    mock.add_orphan_row("mockpod0000101", &extra_tag_a, GPU_SKU, false);
    mock.add_orphan_row("mockpod0000102", &extra_tag_b, GPU_SKU, false);
    let rows_mut = ledger["instances"].as_array_mut().expect("instances array");
    assert_eq!(rows_mut.len(), 1, "{prop}: expected wedge row");
    rows_mut.push(instance_row(
        &pid,
        "aaaa000000000001",
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        None,
        "film",
        "rtx5090",
        2_500_000,
        now,
        true,
    ));
    rows_mut.push(instance_row(
        &pid,
        "bbbb000000000002",
        "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
        None,
        "film",
        "rtx5090",
        2_500_000,
        now,
        true,
    ));
    write_ledger(&sb, "lab", &ledger)?;
    assert_eq!(mock.active_owned_pods(), 2, "{prop}");

    let rec = farm_reconcile(&sb, "film", "lab");
    let rec_json = ok_redacted(&rec, prop);
    assert_eq!(rec_json["instances"], json!([]), "{prop}: {rec_json}");
    let spent = rec_json["spent_micro"].as_u64().unwrap_or(0);
    expected_settled += 3;
    expected_deletes += 2;
    assert!(
        spent >= expected_settled * budget,
        "{prop}: expected {expected_settled} ambiguous settlements, got {spent}"
    );
    let counts = mock.counts();
    assert_eq!(counts.creates, expected_creates, "{prop}: reconcile must not create pods");
    assert_eq!(counts.deletes, expected_deletes, "{prop}: deletes: {counts:?}");
    assert_eq!(mock.active_owned_pods(), 0, "{prop}");
    assert!(mock.active_pod_ids().is_empty(), "{prop}");
    assert!(
        mock.all_recorded_pids_dead(),
        "{prop}: orphan worker pids alive"
    );
    assert_eq!(
        mock.foreign_pods_alive(),
        1,
        "{prop}: foreign pod was touched"
    );
    let ledger = read_ledger(&sb, "lab")?;
    assert_eq!(ledger["instances"], json!([]), "{prop}");
    assert_eq!(ledger["spent_micro"].as_u64(), Some(spent), "{prop}");
    assert!(no_use_locks(&sb), "{prop}: orphan use lock");
    mock.assert_clean(prop);
    Ok(())
}

/// Delete confirmation matrix: a 200 null terminate reply while the pod still
/// runs is pending (never assumed deleted); transient 500/502/429/transport
/// faults retain the retiring row and retry cleanly; a real provider delete
/// followed by a 500 reply settles through a 404 status without a second
/// DELETE; repeated empty-pool down/reconcile are idempotent with no traffic.
#[test]
#[ignore = "cloud-mock"]
fn cloud_mock_bb_25d_04_delete_null_confirm_transient_500_and_idempotent_double_delete()
-> Result<()> {
    let prop = "P-BB-25D-04-DELETE";
    let bins = require_cloud_mock(prop);
    let mock = CloudMock::new(Api::Runpod, bins.clone())?;
    let sb = new_cloud_home("t25d-04-delete", &bins, &mock)?;
    let _reaper = hold_reaper_lock(&sb, "lab");
    let installed = install_lab(&sb, Api::Runpod, &["--max-instances", "2"], prop);
    assert_eq!(installed["installed"], "lab", "{prop}: {installed}");
    let budget = charge_micro(2_500_000, 3600);

    let up_pod = |label: &str| -> (String, String, String) {
        let up = farm_up(&sb, "film", "lab", "rtx5090", 1, "300s", &[]);
        let up_json = ok_redacted(&up, prop);
        assert_eq!(up_json["created"], 1, "{prop} {label}: {up_json}");
        let status = status_checked(&sb, "film", "lab", prop);
        let rows = status["instances"].as_array().cloned().unwrap_or_default();
        assert_eq!(rows.len(), 1, "{prop} {label}: {status}");
        let row = &rows[0];
        assert_eq!(row["retiring"], false, "{prop} {label}: {row}");
        assert_eq!(row["reserved_micro"], budget, "{prop} {label}: {row}");
        let id = row["id"].as_str().expect("id").to_owned();
        let tag = row["tag"].as_str().expect("tag").to_owned();
        let invite = row["invite"].as_str().expect("invite").to_owned();
        (id, tag, invite)
    };

    // (a) 200 null body while the provider row remains RUNNING.
    let (id, tag, _invite) = up_pod("200-null");
    let deletes_before = mock.counts().deletes;
    mock.lock()
        .delete_faults
        .push_back(DeleteFault::KeepAlive(HttpAction::Reply(
            HttpResponse::json(200, &Value::Null),
        )));
    let down = farm_down(&sb, "film", "lab");
    let err = err_redacted(&down, prop);
    down.assert_exit(prop, 2);
    let message = err
        .pointer("/error/message")
        .and_then(Value::as_str)
        .unwrap_or("");
    assert!(
        message.contains(&format!("cloud termination still pending for {tag}")),
        "{prop}: pending wording missing: {message}"
    );
    assert!(
        message.contains("still live after terminate"),
        "{prop}: 200 null must not be trusted as deleted: {message}"
    );
    assert_eq!(
        mock.counts().deletes,
        deletes_before,
        "{prop}: KeepAlive must not count a provider delete"
    );
    assert_eq!(mock.active_owned_pods(), 1, "{prop}");
    assert_eq!(mock.live_worker_pods(), 1, "{prop}");
    // Note: farm down revokes the invite grant before calling provider DELETE,
    // so the ephemeral worker process itself may already have exited cleanly
    // while the provider-side pod row remains active (active_owned_pods == 1).
    let status = status_checked(&sb, "film", "lab", prop);
    let rows = status["instances"].as_array().cloned().unwrap_or_default();
    assert_eq!(rows.len(), 1, "{prop}: retiring row lost: {status}");
    assert_eq!(rows[0]["id"], id.as_str(), "{prop}");
    assert_eq!(rows[0]["retiring"], true, "{prop}");
    assert_eq!(rows[0]["reserved_micro"], budget, "{prop}");
    assert_eq!(status["spent_micro"], 0, "{prop}");
    {
        let guard = mock.lock();
        let machine = guard
            .machines
            .iter()
            .find(|machine| machine.id == id)
            .expect("provider row");
        assert!(
            machine.exists && machine.state == "RUNNING",
            "{prop}: provider row changed despite null reply"
        );
    }
    let rec = farm_reconcile(&sb, "film", "lab");
    let rec_json = ok_redacted(&rec, prop);
    assert_eq!(rec_json["instances"], json!([]), "{prop}: {rec_json}");
    assert!(
        rec_json["spent_micro"]
            .as_u64()
            .is_some_and(|spent| spent > 0),
        "{prop}: no settlement after retry"
    );
    assert_eq!(mock.counts().deletes, deletes_before + 1, "{prop}");
    assert_eq!(mock.active_owned_pods(), 0, "{prop}");
    assert!(mock.all_recorded_pids_dead(), "{prop}: worker pid alive");
    assert!(no_use_locks(&sb), "{prop}: orphan use lock");
    mock.assert_clean(prop);

    // (b) Transient delete faults keep the row and retry succeeds.
    let cases: Vec<(&str, DeleteFault, &str, bool)> = vec![
        (
            "500",
            DeleteFault::KeepAlive(HttpAction::Reply(HttpResponse::json(
                500,
                &json!({"detail": "internal error"}),
            ))),
            "provider rejected the request",
            false,
        ),
        (
            "502",
            DeleteFault::KeepAlive(HttpAction::Reply(HttpResponse::json(
                502,
                &json!({"detail": "bad gateway"}),
            ))),
            "provider rejected the request",
            true,
        ),
        (
            "429",
            DeleteFault::KeepAlive(HttpAction::Reply(HttpResponse::json(
                429,
                &json!({"detail": "rate limited"}),
            ))),
            "provider termination pending",
            false,
        ),
        (
            "drop",
            DeleteFault::KeepAlive(HttpAction::DropConnection),
            "provider connection failed",
            true,
        ),
    ];
    for (label, fault, cause, use_down) in cases {
        let (id, tag, _invite) = up_pod(label);
        let deletes_before = mock.counts().deletes;
        let spent_before = status_checked(&sb, "film", "lab", prop)["spent_micro"]
            .as_u64()
            .unwrap_or(0);
        mock.lock().delete_faults.push_back(fault);
        let _ = use_down;
        let out = farm_down(&sb, "film", "lab");
        let err = err_redacted(&out, prop);
        out.assert_exit(prop, 2);
        let message = err
            .pointer("/error/message")
            .and_then(Value::as_str)
            .unwrap_or("");
        assert!(
            message.contains(&format!("cloud termination still pending for {tag}")),
            "{prop} {label}: pending wording missing: {message}"
        );
        assert!(
            message.contains(&format!("provider terminate failed for {id}")),
            "{prop} {label}: terminate failure missing: {message}"
        );
        assert!(
            message.contains(cause),
            "{prop} {label}: expected {cause:?} in {message}"
        );
        assert_eq!(mock.counts().deletes, deletes_before, "{prop} {label}");
        assert_eq!(mock.active_owned_pods(), 1, "{prop} {label}");
        // Invite revocation may already have stopped the ephemeral worker;
        // the provider-side pod itself must still be tracked as active.
        assert_eq!(mock.live_worker_pods(), 1, "{prop} {label}");
        let status = status_checked(&sb, "film", "lab", prop);
        let rows = status["instances"].as_array().cloned().unwrap_or_default();
        assert_eq!(rows.len(), 1, "{prop} {label}: {status}");
        assert_eq!(rows[0]["id"], id.as_str(), "{prop} {label}");
        assert_eq!(rows[0]["retiring"], true, "{prop} {label}");
        assert_eq!(rows[0]["reserved_micro"], budget, "{prop} {label}");
        assert_eq!(
            status["spent_micro"].as_u64(),
            Some(spent_before),
            "{prop} {label}: premature debit"
        );
        let rec = farm_reconcile(&sb, "film", "lab");
        let rec_json = ok_redacted(&rec, prop);
        assert_eq!(
            rec_json["instances"],
            json!([]),
            "{prop} {label}: {rec_json}"
        );
        assert!(
            rec_json["spent_micro"]
                .as_u64()
                .is_some_and(|spent| spent > spent_before),
            "{prop} {label}: no settlement"
        );
        assert_eq!(
            mock.counts().deletes,
            deletes_before + 1,
            "{prop} {label}: retry delete count"
        );
        assert_eq!(mock.active_owned_pods(), 0, "{prop} {label}");
        assert!(mock.all_recorded_pids_dead(), "{prop} {label}");
        assert!(no_use_locks(&sb), "{prop} {label}: orphan use lock");
        mock.assert_clean(prop);
    }

    // (c) Provider delete succeeded but the reply was 500; the next reconcile
    // confirms 404 and settles without issuing a duplicate DELETE.
    let (id, tag, _invite) = up_pod("delete-then-500");
    let deletes_before = mock.counts().deletes;
    let double_before = mock.counts().double_deletes;
    let spent_before = status_checked(&sb, "film", "lab", prop)["spent_micro"]
        .as_u64()
        .unwrap_or(0);
    mock.lock()
        .delete_faults
        .push_back(DeleteFault::DeleteThen(HttpAction::Reply(
            HttpResponse::json(500, &json!({"detail": "internal error"})),
        )));
    let out = farm_down(&sb, "film", "lab");
    let err = err_redacted(&out, prop);
    out.assert_exit(prop, 2);
    let message = err
        .pointer("/error/message")
        .and_then(Value::as_str)
        .unwrap_or("");
    assert!(
        message.contains(&format!("cloud termination still pending for {tag}")),
        "{prop}: {message}"
    );
    assert!(
        message.contains(&format!("provider terminate failed for {id}")),
        "{prop}: {message}"
    );
    assert_eq!(mock.counts().deletes, deletes_before + 1, "{prop}");
    assert_eq!(mock.active_owned_pods(), 0, "{prop}");
    assert!(mock.all_recorded_pids_dead(), "{prop}");
    let status = status_checked(&sb, "film", "lab", prop);
    let rows = status["instances"].as_array().cloned().unwrap_or_default();
    assert_eq!(rows.len(), 1, "{prop}: row must be retained: {status}");
    assert_eq!(rows[0]["id"], id.as_str(), "{prop}");
    assert_eq!(rows[0]["retiring"], true, "{prop}");
    assert_eq!(
        status["spent_micro"].as_u64(),
        Some(spent_before),
        "{prop}: premature debit"
    );
    let rec = farm_reconcile(&sb, "film", "lab");
    let rec_json = ok_redacted(&rec, prop);
    assert_eq!(rec_json["instances"], json!([]), "{prop}: {rec_json}");
    assert!(
        rec_json["spent_micro"]
            .as_u64()
            .is_some_and(|spent| spent > spent_before),
        "{prop}: no settlement"
    );
    assert_eq!(
        mock.counts().deletes,
        deletes_before + 1,
        "{prop}: duplicate DELETE issued"
    );
    assert_eq!(
        mock.counts().double_deletes,
        double_before,
        "{prop}: duplicate DELETE counted"
    );
    assert!(
        mock.counts().confirmed_404 >= 1,
        "{prop}: expected 404 confirmation"
    );
    assert_eq!(mock.active_owned_pods(), 0, "{prop}");
    assert!(no_use_locks(&sb), "{prop}: orphan use lock");
    mock.assert_clean(prop);

    // (d) Repeated down/reconcile on an empty pool are idempotent and silent.
    let before_requests = mock.counts().requests;
    let spent_final = status_checked(&sb, "film", "lab", prop)["spent_micro"]
        .as_u64()
        .unwrap_or(0);
    for (label, out) in [
        ("down", farm_down(&sb, "film", "lab")),
        ("reconcile", farm_reconcile(&sb, "film", "lab")),
        ("down-again", farm_down(&sb, "film", "lab")),
    ] {
        let value = ok_redacted(&out, prop);
        assert_eq!(value["instances"], json!([]), "{prop} {label}: {value}");
        assert_eq!(
            value["spent_micro"].as_u64(),
            Some(spent_final),
            "{prop} {label}: spend changed"
        );
    }
    assert_eq!(
        mock.counts().requests,
        before_requests,
        "{prop}: empty pool contacted provider"
    );
    assert_eq!(mock.active_owned_pods(), 0, "{prop}");
    assert!(no_use_locks(&sb), "{prop}");
    mock.assert_clean(prop);
    Ok(())
}

/// No-join provider rows are not auto-failed during startup wait (the boot
/// bound is 300 s); process loss plus explicit down terminates the provider pod,
/// and a pushed terminated health verdict makes the broker reject the pending
/// grant promptly. Mid-render pod death on a 2-pod cloud-only sequence lets the
/// survivor finish all 8 frames and teardown to zero pods; single-pod death
/// fails cleanly without hanging or leaving a pod behind.
#[test]
#[ignore = "cloud-mock"]
fn cloud_mock_bb_25d_04_unhealthy_no_join_pod_and_mid_render_pod_death() -> Result<()> {
    let prop = "P-BB-25D-04-POD-DEATH";
    let Some(real_cycles) = require_cycles(prop) else {
        return Ok(());
    };
    let _blood = require_blood(prop);
    let bins = require_cloud_mock(prop);
    let slow = SlowCyclesRuntime::from_bins(&bins, &real_cycles, 0.5, "t25d04")?;

    // (a1) NoJoin with state EXITED: bounded observation shows the CLI stays
    // pending rather than failing fast; killing the owning process and running
    // farm down terminates the provider row to zero active pods.
    {
        let mock = CloudMock::new(Api::Runpod, slow.bins.clone())?;
        let sb = new_cloud_home("t25d-04-nojoin-exit", &slow.bins, &mock)?;
        let _reaper = hold_reaper_lock(&sb, "lab");
        let installed = install_lab(&sb, Api::Runpod, &["--max-instances", "2"], prop);
        assert_eq!(installed["installed"], "lab", "{prop}: {installed}");
        mock.lock().create_faults.push_back(CreateFault::NoJoin {
            state: "EXITED".to_owned(),
        });
        let mut cmd = sb.ba_cmd();
        cmd.args([
            "--session",
            "film",
            "farm",
            "up",
            "--provider",
            "lab",
            "--preset",
            "rtx5090",
            "--count",
            "1",
            "--keep-warm",
            "60s",
        ]);
        let mut child = ChildGuard::spawn(cmd, &sb.logs_dir, "up-nojoin-exited")?;
        wait_until(
            Duration::from_secs(20),
            Duration::from_millis(50),
            &format!("{prop}: no-join EXITED create committed"),
            || {
                mock.counts().creates == 1
                    && ledger_rows(&sb).iter().any(|row| row["id"].is_string())
            },
        )
        .unwrap_or_else(|error| panic!("{prop}: {error:#}"));
        assert_eq!(mock.active_owned_pods(), 1, "{prop}");
        {
            let guard = mock.lock();
            assert_eq!(guard.machines[0].state, "EXITED", "{prop}");
        }
        let until = Instant::now() + Duration::from_secs(2);
        wait_until(
            Duration::from_secs(5),
            Duration::from_millis(25),
            &format!("{prop}: no-join observation window"),
            || Instant::now() >= until,
        )
        .unwrap_or_else(|error| panic!("{prop}: {error:#}"));
        assert!(
            child.try_wait().is_none(),
            "{prop}: NoJoin EXITED up exited early: stdout={} stderr={}",
            child.stdout_text(),
            child.stderr_text()
        );
        assert_child_clean(&child, prop);
        child.kill_group();
        let down = farm_down(&sb, "film", "lab");
        let down_json = ok_redacted(&down, prop);
        assert_eq!(down_json["instances"], json!([]), "{prop}: {down_json}");
        assert!(
            down_json["spent_micro"]
                .as_u64()
                .is_some_and(|spent| spent > 0),
            "{prop}: no spend settled after down"
        );
        assert_eq!(mock.counts().creates, 1, "{prop}");
        assert_eq!(mock.counts().deletes, 1, "{prop}");
        assert_eq!(mock.active_owned_pods(), 0, "{prop}");
        assert!(mock.all_recorded_pids_dead(), "{prop}");
        assert!(no_use_locks(&sb), "{prop}: orphan use lock");
        mock.assert_clean(prop);
    }

    // (a2) NoJoin with state FAILED plus a terminated health verdict: the
    // broker revokes the pending grant, the CLI fails promptly, and lease
    // cleanup deletes the provider row to zero active pods.
    {
        let mock = CloudMock::new(Api::Runpod, slow.bins.clone())?;
        let sb = new_cloud_home("t25d-04-nojoin-fail", &slow.bins, &mock)?;
        let _reaper = hold_reaper_lock(&sb, "lab");
        let installed = install_lab(&sb, Api::Runpod, &["--max-instances", "2"], prop);
        assert_eq!(installed["installed"], "lab", "{prop}: {installed}");
        mock.lock().create_faults.push_back(CreateFault::NoJoin {
            state: "FAILED".to_owned(),
        });
        let mut cmd = sb.ba_cmd();
        cmd.args([
            "--session",
            "film",
            "farm",
            "up",
            "--provider",
            "lab",
            "--preset",
            "rtx5090",
            "--count",
            "1",
            "--keep-warm",
            "60s",
        ]);
        let mut child = ChildGuard::spawn(cmd, &sb.logs_dir, "up-nojoin-failed")?;
        wait_until(
            Duration::from_secs(20),
            Duration::from_millis(50),
            &format!("{prop}: no-join FAILED create committed"),
            || {
                mock.counts().creates == 1
                    && ledger_rows(&sb).iter().any(|row| row["id"].is_string())
            },
        )
        .unwrap_or_else(|error| panic!("{prop}: {error:#}"));
        let row = ledger_rows(&sb)
            .into_iter()
            .find(|row| row["id"].is_string())
            .expect("no-join row");
        let invite = row["invite"].as_str().expect("invite").to_owned();
        let health = admin_cmd(&sb, &["health", invite.as_str(), "terminated"]);
        health.assert_ok(prop);
        let exit = wait_child_exit(&mut child, Duration::from_secs(15), prop);
        assert!(
            !exit.success(),
            "{prop}: NoJoin FAILED up unexpectedly succeeded"
        );
        let err = child_error_envelope(&child, prop);
        let message = err
            .pointer("/error/message")
            .and_then(Value::as_str)
            .unwrap_or("");
        assert!(
            message.contains("all cloud workers disappeared or became unavailable")
                && message.contains("state=gone"),
            "{prop}: unexpected no-join failure: {message}"
        );
        assert_eq!(mock.counts().creates, 1, "{prop}");
        assert_eq!(mock.counts().deletes, 1, "{prop}");
        assert_eq!(mock.active_owned_pods(), 0, "{prop}");
        assert!(mock.all_recorded_pids_dead(), "{prop}");
        assert!(ledger_rows(&sb).is_empty(), "{prop}: ledger not settled");
        let spent = read_ledger(&sb, "lab")?["spent_micro"]
            .as_u64()
            .unwrap_or(0);
        assert!(spent > 0, "{prop}: no spend settled");
        let down = farm_down(&sb, "film", "lab");
        let down_json = ok_redacted(&down, prop);
        assert_eq!(down_json["instances"], json!([]), "{prop}: {down_json}");
        assert!(no_use_locks(&sb), "{prop}: orphan use lock");
        mock.assert_clean(prop);
    }

    // (b) Two-pod cloud-only sequence: kill one pod after both are rendering
    // and report its grant terminated; the survivor must finish all 8 frames
    // and teardown must reach zero owned pods and an empty ledger.
    {
        let mock = CloudMock::new(Api::Runpod, slow.bins.clone())?;
        let sb = new_cloud_home("t25d-04-death-pair", &slow.bins, &mock)?;
        let _reaper = hold_reaper_lock(&sb, "lab");
        let installed = install_lab(&sb, Api::Runpod, &["--max-instances", "2"], prop);
        assert_eq!(installed["installed"], "lab", "{prop}: {installed}");
        let script = sb.write_file("scene.blood", RENDER_SCENE_BLOOD)?;
        let build = sb.run_blood_file("film", &script, &["--no-qa"])?;
        build.assert_ok(prop);
        let out_dir = sb.work_dir.join("pair-frames");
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
            "2",
            "--cloud-only",
            "--width",
            "128",
            "--height",
            "72",
            "--frame_start",
            "1",
            "--frame_end",
            "8",
            "--samples",
            "2",
            "--out_dir",
            out_s.as_str(),
        ]);
        let mut child = ChildGuard::spawn(cmd, &sb.logs_dir, "render-pair")?;
        wait_until(
            Duration::from_secs(90),
            Duration::from_millis(50),
            &format!("{prop}: two pods rendering"),
            || {
                let rows = ledger_rows(&sb);
                let invocations = pod_invocations(&mock);
                rows.len() == 2
                    && rows.iter().all(|row| row["id"].is_string())
                    && mock.active_owned_pods() == 2
                    && png_count(&out_dir) >= 2
                    && invocations.len() == 2
                    && invocations.iter().all(|&count| count >= 1)
            },
        )
        .unwrap_or_else(|error| panic!("{prop}: {error:#}"));
        let rows = ledger_rows(&sb);
        let id1 = rows[0]["id"].as_str().expect("id1").to_owned();
        let invite1 = rows[0]["invite"].as_str().expect("invite1").to_owned();
        assert!(
            mock.kill_pod(&id1, Some("EXITED")),
            "{prop}: pod {id1} missing from mock"
        );
        let health = admin_cmd(&sb, &["health", invite1.as_str(), "terminated"]);
        health.assert_ok(prop);
        {
            let guard = mock.lock();
            for machine in &guard.machines {
                if machine.exists
                    && machine.id != id1
                    && let Some(pod) = machine.pod.as_ref()
                {
                    set_node_cycles_delay(&pod.sb, 0.0);
                }
            }
        }
        let exit = wait_child_exit(&mut child, Duration::from_secs(60), prop);
        assert!(
            exit.success(),
            "{prop}: survivor render failed: {}",
            child.stderr_text()
        );
        let result = child_ok_json(&child, prop);
        assert_eq!(result["frames_rendered"], 8, "{prop}: {result}");
        for frame in 1..=8u32 {
            let path = out_dir.join(format!("frame_{frame:04}.png"));
            let image = read_image(&path)
                .unwrap_or_else(|error| panic!("{prop}: frame {frame} invalid PNG: {error:#}"));
            assert_eq!(
                (image.width, image.height),
                (128, 72),
                "{prop}: frame {frame}"
            );
            assert!(
                image.mean_luma > 0.0 && image.non_black_frac > 0.0,
                "{prop}: frame {frame} is blank"
            );
        }
        wait_until(
            Duration::from_secs(20),
            Duration::from_millis(100),
            &format!("{prop}: pair teardown to zero pods"),
            || mock.active_owned_pods() == 0 && mock.all_recorded_pids_dead(),
        )
        .unwrap_or_else(|error| panic!("{prop}: {error:#}"));
        assert_eq!(mock.counts().creates, 2, "{prop}");
        assert_eq!(
            mock.counts().deletes,
            2,
            "{prop}: both pods must be terminated"
        );
        assert!(ledger_rows(&sb).is_empty(), "{prop}: ledger not settled");
        let spent = read_ledger(&sb, "lab")?["spent_micro"]
            .as_u64()
            .unwrap_or(0);
        assert!(spent > 0, "{prop}: no spend settled");
        let down = farm_down(&sb, "film", "lab");
        let down_json = ok_redacted(&down, prop);
        assert_eq!(down_json["instances"], json!([]), "{prop}: {down_json}");
        assert!(no_use_locks(&sb), "{prop}: orphan use lock");
        mock.assert_clean(prop);
        sb.shutdown_session("film");
    }

    // (c) Single-pod death mid-render fails cleanly without hanging and
    // tears down to zero owned pods.
    {
        let mock = CloudMock::new(Api::Runpod, slow.bins.clone())?;
        let sb = new_cloud_home("t25d-04-death-one", &slow.bins, &mock)?;
        let _reaper = hold_reaper_lock(&sb, "lab");
        let installed = install_lab(&sb, Api::Runpod, &["--max-instances", "1"], prop);
        assert_eq!(installed["installed"], "lab", "{prop}: {installed}");
        let script = sb.write_file("scene.blood", RENDER_SCENE_BLOOD)?;
        let build = sb.run_blood_file("film", &script, &["--no-qa"])?;
        build.assert_ok(prop);
        let out_dir = sb.work_dir.join("single-frames");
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
            "128",
            "--height",
            "72",
            "--frame_start",
            "1",
            "--frame_end",
            "8",
            "--samples",
            "2",
            "--out_dir",
            out_s.as_str(),
        ]);
        let mut child = ChildGuard::spawn(cmd, &sb.logs_dir, "render-single")?;
        wait_until(
            Duration::from_secs(90),
            Duration::from_millis(50),
            &format!("{prop}: single pod rendering"),
            || {
                let rows = ledger_rows(&sb);
                rows.len() == 1
                    && rows[0]["id"].is_string()
                    && mock.active_owned_pods() == 1
                    && png_count(&out_dir) >= 1
            },
        )
        .unwrap_or_else(|error| panic!("{prop}: {error:#}"));
        let rows = ledger_rows(&sb);
        let id = rows[0]["id"].as_str().expect("id").to_owned();
        let invite = rows[0]["invite"].as_str().expect("invite").to_owned();
        assert!(
            mock.kill_pod(&id, Some("EXITED")),
            "{prop}: pod {id} missing from mock"
        );
        let health = admin_cmd(&sb, &["health", invite.as_str(), "terminated"]);
        health.assert_ok(prop);
        let exit = wait_child_exit(&mut child, Duration::from_secs(25), prop);
        assert!(!exit.success(), "{prop}: single-pod death render succeeded");
        assert!(
            exit.code().is_some(),
            "{prop}: render died to a signal: {exit:?}"
        );
        let err = child_error_envelope(&child, prop);
        let message = err
            .pointer("/error/message")
            .and_then(Value::as_str)
            .unwrap_or("");
        assert!(
            message.contains("unavailable"),
            "{prop}: expected worker unavailable wording: {message}"
        );
        let complete = (1..=8u32)
            .filter(|frame| out_dir.join(format!("frame_{frame:04}.png")).is_file())
            .count();
        assert!(
            complete < 8,
            "{prop}: single dead pod produced all 8 frames ({complete})"
        );
        wait_until(
            Duration::from_secs(20),
            Duration::from_millis(100),
            &format!("{prop}: single teardown to zero pods"),
            || {
                mock.active_owned_pods() == 0
                    && mock.all_recorded_pids_dead()
                    && ledger_rows(&sb).is_empty()
            },
        )
        .unwrap_or_else(|error| panic!("{prop}: {error:#}"));
        assert_eq!(mock.counts().creates, 1, "{prop}");
        assert_eq!(mock.counts().deletes, 1, "{prop}");
        let spent = read_ledger(&sb, "lab")?["spent_micro"]
            .as_u64()
            .unwrap_or(0);
        assert!(spent > 0, "{prop}: no spend settled");
        let down = farm_down(&sb, "film", "lab");
        let down_json = ok_redacted(&down, prop);
        assert_eq!(down_json["instances"], json!([]), "{prop}: {down_json}");
        assert!(no_use_locks(&sb), "{prop}: orphan use lock");
        mock.assert_clean(prop);
        sb.shutdown_session("film");
    }
    Ok(())
}

/// Farm preflight refuses missing camera, non-Cycles engines, missing linked
/// masters and secret-denylisted linked assets before any provider request or
/// reservation is made, leaving the ledger and output directory untouched.
#[test]
#[ignore = "cloud-mock"]
fn cloud_mock_bb_25d_04_preflight_blocks_invalid_scene_before_create() -> Result<()> {
    let prop = "P-BB-25D-04-PREFLIGHT";
    let _blood = require_blood(prop);
    let bins = require_cloud_mock(prop);
    let mock = CloudMock::new(Api::Runpod, bins.clone())?;
    let sb = new_cloud_home("t25d-04-preflight", &bins, &mock)?;
    let _reaper = hold_reaper_lock(&sb, "lab");
    let installed = install_lab(&sb, Api::Runpod, &["--max-instances", "1"], prop);
    assert_eq!(installed["installed"], "lab", "{prop}: {installed}");

    // (a) Scene with no active camera.
    let no_camera = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    s.frame_range(1i32, 2i32)?
    s.sky(0.08, 0.12, 0.18)?
    let _ = s.box("Cube", 1.2, 1.2, 1.2)?.at(0.0, 0.0, 0.6)?
    let _ = s.light(baku.point(500.0, 0.2).at(1.5, -2.0, 2.5))?
}
"#;
    let script = sb.write_file("nocam.blood", no_camera)?;
    let build = sb.run_blood_file("nocam", &script, &["--no-qa"])?;
    build.assert_ok(prop);
    assert_preflight_refused(
        &sb,
        &mock,
        "nocam",
        &sb.work_dir.join("nocam-out"),
        "missing_camera",
        prop,
    );

    // (b) Non-Cycles engine (Workbench).
    let workbench = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("BLENDER_WORKBENCH")?
    s.frame_range(1i32, 2i32)?
    s.sky(0.08, 0.12, 0.18)?
    let _ = s.box("Cube", 1.2, 1.2, 1.2)?.at(0.0, 0.0, 0.6)?
    s.shot(baku.Shot { frame: 1u32, name: "Cam", camera: baku.camera(42.0).at(0.0, -4.5, 1.8).look_at(0.0, 0.0, 0.6) })?
}
"#;
    let script = sb.write_file("wb.blood", workbench)?;
    let build = sb.run_blood_file("wb", &script, &["--no-qa"])?;
    build.assert_ok(prop);
    assert_preflight_refused(
        &sb,
        &mock,
        "wb",
        &sb.work_dir.join("wb-out"),
        "not_cycles",
        prop,
    );

    let studio = sb.root.join("studio");
    let author_master = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    s.frame_range(1i32, 2i32)?
    let _ = s.box("Asset", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.5)?
    s.save_blend_ex("master.blend", baku.SaveBlendOptions { relative_remap: true, autopack: false, compress: false, copy: false })?
}
"#;
    let author_shot = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    s.frame_range(1i32, 2i32)?
    let _ = s.link_asset("linked_master.blend", "Asset", true)?
    s.sky(0.08, 0.12, 0.18)?
    let _ = s.box("Floor", 4.0, 4.0, 0.1)?.at(0.0, 0.0, -0.1)?
    let _ = s.light(baku.point(800.0, 0.3).at(1.5, -2.0, 2.5))?
    s.shot(baku.Shot { frame: 1u32, name: "Cam", camera: baku.camera(42.0).at(0.0, -4.5, 1.8).look_at(0.0, 0.0, 0.5) })?
    s.save_blend_ex("shot.blend", baku.SaveBlendOptions { relative_remap: true, autopack: false, compress: false, copy: false })?
}
"#;

    // (c1) Shot whose linked master was removed after opening the session.
    let linked_dir = studio.join("linked");
    fs::create_dir_all(&linked_dir)?;
    run_blood_in(
        &sb,
        "author-missing",
        &linked_dir,
        "master.blood",
        author_master,
        prop,
    );
    let master = linked_dir.join("master.blend");
    assert!(master.is_file(), "{prop}: master.blend not authored");
    symlink(&master, linked_dir.join("linked_master.blend"))?;
    run_blood_in(
        &sb,
        "shot-missing",
        &linked_dir,
        "shot.blood",
        author_shot,
        prop,
    );
    let shot = linked_dir.join("shot.blend");
    assert!(shot.is_file(), "{prop}: linked shot.blend not authored");
    open_blend(&sb, "missing", prop, &shot);
    fs::remove_file(&master)?;
    assert_preflight_refused(
        &sb,
        &mock,
        "missing",
        &sb.work_dir.join("missing-out"),
        "missing_data",
        prop,
    );

    // (c2) Shot whose linked asset symlink resolves into the home .ssh directory.
    let ssh_dir = sb.home.join(".ssh");
    fs::create_dir_all(&ssh_dir)?;
    run_blood_in(
        &sb,
        "author-secret",
        &ssh_dir,
        "secret_master.blood",
        author_master,
        prop,
    );
    let secret_master = ssh_dir.join("master.blend");
    assert!(secret_master.is_file(), "{prop}: secret master authored");
    let id_ed25519 = ssh_dir.join("id_ed25519");
    symlink(&secret_master, &id_ed25519)?;
    let secret_dir = studio.join("secret");
    fs::create_dir_all(&secret_dir)?;
    symlink(&id_ed25519, secret_dir.join("linked_master.blend"))?;
    run_blood_in(
        &sb,
        "shot-secret",
        &secret_dir,
        "shot.blood",
        author_shot,
        prop,
    );
    let secret_shot = secret_dir.join("shot.blend");
    assert!(
        secret_shot.is_file(),
        "{prop}: secret shot.blend not authored"
    );
    open_blend(&sb, "secret", prop, &secret_shot);
    assert_preflight_refused(
        &sb,
        &mock,
        "secret",
        &sb.work_dir.join("secret-out"),
        "asset_outside_root",
        prop,
    );

    assert_eq!(
        mock.counts().requests,
        0,
        "{prop}: provider contacted during preflight"
    );
    assert_eq!(mock.active_owned_pods(), 0, "{prop}");
    let ledger = read_ledger(&sb, "lab")?;
    assert_eq!(ledger["instances"], json!([]), "{prop}: {ledger}");
    assert_eq!(ledger["spent_micro"], 0, "{prop}: {ledger}");
    mock.assert_clean(prop);
    for session in ["nocam", "wb", "missing", "secret"] {
        sb.shutdown_session(session);
    }
    Ok(())
}

/// PBT P-BB-25D-04-PBT: seed 1-2 retiring owned orphan pods plus a foreign
/// pod, then inject random list/status/delete HTTP fault combinations. While
/// faults block cleanup, live provider pods remain tracked by ledger rows;
/// after faults drain, one or two explicit reconciles terminate every owned
/// pod exactly once, clear the ledger, and leave the foreign pod alive.
#[test]
#[ignore = "cloud-mock"]
fn cloud_mock_bb_25d_04_pbt_cleanup_http_fault_sequences() {
    let prop = "P-BB-25D-04-PBT";
    let bins = require_cloud_mock(prop);
    let scenarios = vec![
        FaultPlan {
            pods: 1,
            list: 2,
            status: 0,
            delete: 0,
        },
        FaultPlan {
            pods: 1,
            list: 5,
            status: 0,
            delete: 0,
        },
        FaultPlan {
            pods: 2,
            list: 0,
            status: 3,
            delete: 0,
        },
        FaultPlan {
            pods: 1,
            list: 0,
            status: 1,
            delete: 0,
        },
        FaultPlan {
            pods: 2,
            list: 0,
            status: 4,
            delete: 0,
        },
        FaultPlan {
            pods: 1,
            list: 0,
            status: 0,
            delete: 2,
        },
        FaultPlan {
            pods: 2,
            list: 0,
            status: 0,
            delete: 1,
        },
        FaultPlan {
            pods: 1,
            list: 0,
            status: 0,
            delete: 6,
        },
        FaultPlan {
            pods: 2,
            list: 0,
            status: 0,
            delete: 5,
        },
        FaultPlan {
            pods: 1,
            list: 0,
            status: 0,
            delete: 4,
        },
        FaultPlan {
            pods: 2,
            list: 3,
            status: 2,
            delete: 1,
        },
        FaultPlan {
            pods: 1,
            list: 5,
            status: 0,
            delete: 4,
        },
    ];
    bb_property(prop, 6, gens::constant_from(scenarios), |_cx, plan| {
        let mock = CloudMock::new(Api::Runpod, bins.clone()).expect("cloud mock");
        let sb = new_cloud_home("t25d-04-pbt", &bins, &mock).expect("cloud sandbox");
        let installed = install_lab(&sb, Api::Runpod, &["--max-instances", "4"], prop);
        prop_assert_eq!(installed["installed"].as_str(), Some("lab"), "{prop}");
        let _reaper = hold_reaper_lock(&sb, "lab");
        let now = unix_now();
        let provider_id = ledger_provider_id(&sb, "lab").expect("provider id");
        mock.add_foreign_pod(
            "foreignpod0001",
            "ba-ffffffffffff-0011223344556677",
            GPU_SKU,
        );
        let mut rows = Vec::new();
        let mut seeded = Vec::new();
        for idx in 0u8..plan.pods {
            let suffix = format!("{:016x}", 0x1111_2222_3333_0000u64 + u64::from(idx));
            let invite = format!(
                "{:032x}",
                0xaa00_0000_0000_0000_0000_0000_0000_0000u128 + u128::from(idx)
            );
            let id = format!("mockpod{:07}", idx + 1);
            let row = instance_row(
                &provider_id,
                &suffix,
                &invite,
                Some(&id),
                "film",
                "rtx5090",
                2_500_000,
                now,
                true,
            );
            let tag = row["tag"].as_str().expect("tag").to_owned();
            mock.add_orphan_row(&id, &tag, GPU_SKU, false);
            rows.push(row);
            seeded.push((id, tag));
        }
        let ledger = json!({
            "provider_id": provider_id,
            "spent_micro": 0u64,
            "instances": rows,
            "updated_at": now,
        });
        write_ledger(&sb, "lab", &ledger).expect("seed ledger");
        {
            let mut guard = mock.lock();
            if plan.list != 0 {
                guard.list_faults.push_back(fault_action(plan.list));
            }
            if plan.status != 0 {
                guard.status_faults.push_back(fault_action(plan.status));
            }
            if plan.delete != 0 {
                guard
                    .delete_faults
                    .push_back(DeleteFault::KeepAlive(fault_action(plan.delete)));
            }
        }
        let first = farm_reconcile(&sb, "film", "lab");
        assert_redacted(&first, prop);
        let first_err = err_envelope(&first, prop);
        prop_assert_eq!(first.code, Some(2), "{prop}");
        let first_message = first_err
            .pointer("/error/message")
            .and_then(Value::as_str)
            .unwrap_or("");
        prop_assert!(
            first_message.contains("cloud termination still pending for"),
            "{prop}: {first_message}"
        );
        let after_rows = ledger_rows(&sb);
        prop_assert!(!after_rows.is_empty(), "{prop}: faults must retain rows");
        prop_assert!(after_rows.len() <= usize::from(plan.pods), "{prop}");
        for row in &after_rows {
            let tag = row["tag"].as_str().unwrap_or("");
            let id = row["id"].as_str().unwrap_or("");
            prop_assert!(
                seeded
                    .iter()
                    .any(|(seeded_id, seeded_tag)| seeded_id.as_str() == id
                        && seeded_tag.as_str() == tag),
                "{prop}: unexpected retained row {row}"
            );
            prop_assert_eq!(row["retiring"].as_bool(), Some(true), "{prop}");
        }
        for active in mock.active_pod_ids() {
            prop_assert!(
                after_rows
                    .iter()
                    .any(|row| row["id"].as_str() == Some(active.as_str())),
                "{prop}: live pod {active} dropped from ledger"
            );
        }
        prop_assert_eq!(mock.foreign_pods_alive(), 1, "{prop}");
        {
            let mut guard = mock.lock();
            guard.list_faults.clear();
            guard.status_faults.clear();
            guard.delete_faults.clear();
        }
        let mut final_out = farm_reconcile(&sb, "film", "lab");
        if !final_out.success() {
            final_out = farm_reconcile(&sb, "film", "lab");
        }
        prop_assert!(
            final_out.success(),
            "{prop}: final reconcile failed: {}",
            final_out.summary()
        );
        final_out.assert_no_panic(prop);
        let final_json = final_out.result().expect("final reconcile JSON");
        prop_assert_eq!(
            final_json["instances"].as_array().map(Vec::len),
            Some(0),
            "{prop}"
        );
        prop_assert_eq!(mock.active_owned_pods(), 0, "{prop}");
        prop_assert!(mock.all_recorded_pids_dead(), "{prop}");
        prop_assert_eq!(mock.foreign_pods_alive(), 1, "{prop}");
        let counts = mock.counts();
        prop_assert_eq!(counts.deletes, usize::from(plan.pods), "{prop}");
        prop_assert_eq!(counts.double_deletes, 0, "{prop}");
        let final_ledger = read_ledger(&sb, "lab").expect("final ledger");
        prop_assert_eq!(final_ledger["instances"], json!([]), "{prop}");
        prop_assert!(
            final_ledger["spent_micro"].as_u64().unwrap_or(0) > 0,
            "{prop}: no spend settled"
        );
        prop_assert_eq!(
            final_ledger["spent_micro"],
            final_json["spent_micro"],
            "{prop}"
        );
        prop_assert!(no_use_locks(&sb), "{prop}: orphan use lock");
        mock.assert_clean(prop);
    })
    .check();
}
