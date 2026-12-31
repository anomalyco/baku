//! T25-deep cloud broker accounting: exact cap boundaries, zero-create
//! refusals, over-budget fallback, partial batches, concurrent admission,
//! multi-pod settlement, cumulative funding caps, corrupt-ledger blocking and
//! multi-row dry-run cap oracles.

use crate::farm_deep_common::cloud_mock::*;
use crate::farm_deep_common::*;
use anyhow::Result;
use ba_tear_bb::mock_http::{HttpAction, HttpResponse};
use ba_tear_bb::{Bins, CmdOut, Sandbox, bb_property, require_cloud_mock, wait_until};
use serde_json::{Value, json};
use std::fs;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt, symlink};
use std::sync::Barrier;
use std::time::Duration;
use tear_pbt::prelude::*;

const RENDER_TINY: &[(&str, &str, u64)] = &[("render", "render", 1)];
const RENDER_FULL: &[(&str, &str, u64)] = &[("render", "render", 2_500_000)];
const FALLBACK_PRESETS: &[(&str, &str, u64)] = &[
    ("rtx4090", "rtx4090", 1_200_000),
    ("rtx5090", "rtx5090", 2_500_000),
];

struct LabSpec<'a> {
    presets: &'a [(&'static str, &'static str, u64)],
    max_instances: u32,
    max_usd_per_hour: u64,
    max_total_usd: u64,
    funding_cap_usd: Option<u64>,
    idle_shutdown_s: u64,
    max_lifetime_s: u64,
}

fn write_lab_provider(sb: &Sandbox, spec: &LabSpec<'_>, prop: &str) {
    let mut config: Value = serde_json::from_str(CUSTOM_CONFIG).expect("custom config JSON");
    let mut presets = serde_json::Map::new();
    let mut names = Vec::with_capacity(spec.presets.len());
    for &(name, gpu, rate) in spec.presets {
        names.push(name);
        presets.insert(
            name.to_owned(),
            json!({
                "gpu": gpu,
                "vram_gb": 96,
                "disk_gb": 80,
                "max_usd_per_hour": usd_fixed(rate),
            }),
        );
    }
    config["presets"] = Value::Object(presets);
    config["default_presets"] = json!(names);
    config["limits"] = json!({
        "max_instances": spec.max_instances,
        "max_usd_per_hour": usd_fixed(spec.max_usd_per_hour),
        "max_total_usd": usd_fixed(spec.max_total_usd),
        "idle_shutdown_s": spec.idle_shutdown_s,
        "max_lifetime_s": spec.max_lifetime_s,
    });
    config["funding_cap_usd"] = json!(spec.funding_cap_usd.map(usd_fixed).unwrap_or_default());
    config["namespace"] = json!("isolated");
    config["api_key_env"] = json!(KEY_ENV);
    config["image"] = json!(IMAGE);
    write_provider_wrapper(sb, "lab", &config)
        .unwrap_or_else(|e| panic!("{prop}: write provider wrapper: {e:#}"));
}

fn seed_ledger(
    sb: &Sandbox,
    provider_id: &str,
    spent_micro: u64,
    instances: Vec<Value>,
    updated_at: u64,
    prop: &str,
) {
    let ledger = json!({
        "provider_id": provider_id,
        "spent_micro": spent_micro,
        "instances": instances,
        "updated_at": updated_at,
    });
    write_ledger(sb, "lab", &ledger).unwrap_or_else(|e| panic!("{prop}: seed ledger: {e:#}"));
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
        "could not hold provider reaper lock at {}",
        path.display()
    );
    file
}

fn set_quote(mock: &CloudMock, gpu: &str, micro: u64) {
    mock.set_quote_mode(
        gpu,
        QuoteMode::Custom(json!({"sku": gpu, "vram_gb": 96, "hourly_micro_usd": micro})),
    );
}

fn assert_no_provider_mutation(before: Counts, after: Counts, prop: &str) {
    assert_eq!(
        after.create_attempts, before.create_attempts,
        "{prop}: create attempts changed"
    );
    assert_eq!(after.creates, before.creates, "{prop}: creates changed");
    assert_eq!(after.quotes, before.quotes, "{prop}: quotes changed");
    assert_eq!(after.deletes, before.deletes, "{prop}: deletes changed");
}

fn assert_all_pods_gone(mock: &CloudMock, prop: &str) {
    assert_eq!(
        mock.active_owned_pods(),
        0,
        "{prop}: owned pods remain active"
    );
    assert_eq!(
        mock.live_worker_pods(),
        0,
        "{prop}: live worker pods remain"
    );
    wait_until(
        Duration::from_secs(10),
        Duration::from_millis(25),
        "recorded pod pids dead",
        || mock.all_recorded_pids_dead(),
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}"));
}

fn concurrent_up(sb: &Sandbox, sessions: [&str; 3], prop: &str) -> Vec<CmdOut> {
    let barrier = Barrier::new(sessions.len());
    std::thread::scope(|scope| {
        let handles: Vec<_> = sessions
            .iter()
            .map(|session| {
                let barrier = &barrier;
                let session = *session;
                scope.spawn(move || {
                    barrier.wait();
                    sb.ba_session(
                        session,
                        &[
                            "farm",
                            "up",
                            "--provider",
                            "lab",
                            "--preset",
                            "render",
                            "--count",
                            "1",
                            "--keep-warm",
                            "300s",
                        ],
                    )
                    .unwrap_or_else(|e| panic!("{prop}: concurrent farm up for {session}: {e:#}"))
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
            .collect()
    })
}

fn concurrent_case(bins: &Bins, label: &str, spec: &LabSpec<'_>, expected: &str, prop: &str) {
    let mock = CloudMock::new(Api::Custom, bins.clone()).expect("cloud mock");
    let sb = new_cloud_home(label, bins, &mock).expect("cloud sandbox");
    let _reaper = hold_reaper_lock(&sb, "lab");
    let pid = "c1d2e3f4a5b6";
    set_quote(&mock, "render", 1);
    write_lab_provider(&sb, spec, prop);
    seed_ledger(&sb, pid, 0, Vec::new(), unix_now().saturating_sub(1), prop);

    let outcomes = concurrent_up(&sb, ["filmA", "filmB", "filmC"], prop);
    let mut winners = Vec::new();
    let mut losers = Vec::new();
    for out in outcomes {
        if out.success() {
            winners.push(out);
        } else {
            losers.push(out);
        }
    }
    assert_eq!(
        winners.len(),
        1,
        "{prop} {label}: expected one winner, got {} (losers: {})",
        winners.len(),
        losers
            .iter()
            .map(CmdOut::summary)
            .collect::<Vec<_>>()
            .join(" | ")
    );
    assert_eq!(losers.len(), 2, "{prop} {label}: loser count");
    let win = ok_json(&winners[0], prop);
    assert_eq!(win["provider"], "lab", "{prop} {label}: winner provider");
    assert_eq!(win["created"], 1, "{prop} {label}: winner created");
    assert_eq!(win["reused"], 0, "{prop} {label}: winner reused");
    let invite = win["invites"][0]
        .as_str()
        .expect("winner invite string")
        .to_owned();
    assert_eq!(invite.len(), 32, "{prop} {label}: invite length");
    for loser in &losers {
        let err = err_envelope_code(loser, prop, "VALIDATION_ERROR", 2);
        let message = err["error"]["message"].as_str().unwrap_or("");
        assert!(
            message.contains(expected),
            "{prop} {label}: expected '{expected}', got {message}"
        );
        assert_redacted(loser, prop);
    }
    let counts = mock.counts();
    assert_eq!(counts.create_attempts, 1, "{prop} {label}: racing creates");
    assert_eq!(counts.creates, 1, "{prop} {label}: racing accepted creates");
    assert_eq!(counts.deletes, 0, "{prop} {label}: delete before down");
    assert_eq!(mock.active_owned_pods(), 1, "{prop} {label}: active pods");
    assert_eq!(mock.live_worker_pods(), 1, "{prop} {label}: live pods");
    let ledger = read_ledger(&sb, "lab").expect("read ledger");
    let rows = ledger["instances"].as_array().expect("ledger rows");
    assert_eq!(rows.len(), 1, "{prop} {label}: ledger rows");
    assert_eq!(rows[0]["invite"], json!(invite));
    assert_eq!(rows[0]["reserved_micro"], 2, "{prop} {label}: reservation");
    assert_eq!(rows[0]["rate_micro"], 1, "{prop} {label}: rate");
    assert_eq!(ledger["spent_micro"], 0, "{prop} {label}: spend before down");

    let down = farm_down(&sb, "film", "lab");
    let down_json = ok_json(&down, prop);
    assert_eq!(
        down_json["instances"],
        json!([]),
        "{prop} {label}: down instances"
    );
    assert_eq!(
        down_json["spent_micro"], 1,
        "{prop} {label}: short-run settlement"
    );
    assert_eq!(
        mock.counts().deletes,
        1,
        "{prop} {label}: down delete count"
    );
    assert!(
        mock.counts().confirmed_404 >= 1,
        "{prop} {label}: termination unconfirmed"
    );
    assert_all_pods_gone(&mock, prop);
    assert!(no_use_locks(&sb), "{prop} {label}: orphan .use lock after down");
    let ledger = read_ledger(&sb, "lab").expect("read ledger");
    assert_eq!(ledger["instances"], json!([]));
    assert_eq!(ledger["spent_micro"], 1);
    mock.assert_clean(prop);
}

#[test]
#[ignore = "cloud-mock"]
fn cloud_mock_bb_25d_02_exact_cap_boundaries_zero_create_and_overbudget_fallback() -> Result<()> {
    let prop = "P-BB-25d-02";
    let bins = require_cloud_mock(prop);
    let mock = CloudMock::new(Api::Custom, bins.clone())?;
    let sb = new_cloud_home("t25d-02-caps", &bins, &mock)?;
    let _reaper = hold_reaper_lock(&sb, "lab");
    let pid = "a1b2c3d4e5f6";
    seed_ledger(
        &sb,
        pid,
        0,
        Vec::new(),
        unix_now().saturating_sub(1),
        prop,
    );
    let ledger_before = fs::read(ledger_path(&sb, "lab"))?;

    // --max-instances: count = cap passes admission; cap + 1 is refused with
    // zero provider HTTP traffic and the ledger untouched.
    write_lab_provider(
        &sb,
        &LabSpec {
            presets: RENDER_FULL,
            max_instances: 1,
            max_usd_per_hour: 10_000_000,
            max_total_usd: 10_000_000,
            funding_cap_usd: None,
            idle_shutdown_s: 600,
            max_lifetime_s: 0,
        },
        prop,
    );
    let out = farm_up(&sb, "film", "lab", "render", 2, "60s", &[]);
    let err = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
    assert!(
        err["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("cloud instance limit exceeded")),
        "{prop}: expected instance limit refusal, got {err}"
    );
    assert_eq!(
        mock.counts().requests,
        0,
        "{prop}: instance refusal hit provider HTTP"
    );
    assert_eq!(
        fs::read(ledger_path(&sb, "lab"))?,
        ledger_before,
        "{prop}: instance refusal rewrote ledger"
    );
    assert!(
        !sb.config_home.join("baku/workers.json").exists(),
        "{prop}: instance refusal started a broker"
    );

    // Per-request --max-usd - 1 micro is refused before any provider call.
    let cap = usd_fixed(2_583_333);
    let out = farm_up(&sb, "film", "lab", "render", 1, "60s", &["--max-usd", &cap]);
    let err = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
    assert!(
        err["error"]["message"].as_str().is_some_and(|m| m
            .contains("cloud reservation exceeds --max-usd: $2.583334 required, $2.583333 available")),
        "{prop}: expected --max-usd boundary refusal, got {err}"
    );
    assert_eq!(mock.counts().requests, 0, "{prop}: --max-usd refusal hit HTTP");
    assert_eq!(
        fs::read(ledger_path(&sb, "lab"))?,
        ledger_before,
        "{prop}: --max-usd refusal rewrote ledger"
    );

    // --max-usd-per-hour - 1 micro is refused before any provider call.
    write_lab_provider(
        &sb,
        &LabSpec {
            presets: RENDER_FULL,
            max_instances: 2,
            max_usd_per_hour: 2_499_999,
            max_total_usd: 10_000_000,
            funding_cap_usd: None,
            idle_shutdown_s: 600,
            max_lifetime_s: 0,
        },
        prop,
    );
    let out = farm_up(&sb, "film", "lab", "render", 1, "60s", &[]);
    let err = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
    assert!(
        err["error"]["message"].as_str().is_some_and(|m| m
            .contains("cloud hourly spend limit exceeded: $2.500000 required, $2.499999 available")),
        "{prop}: expected hourly boundary refusal, got {err}"
    );
    assert_eq!(mock.counts().requests, 0, "{prop}: hourly refusal hit HTTP");
    assert_eq!(
        fs::read(ledger_path(&sb, "lab"))?,
        ledger_before,
        "{prop}: hourly refusal rewrote ledger"
    );

    // --max-total-usd - 1 micro is refused before any provider call.
    write_lab_provider(
        &sb,
        &LabSpec {
            presets: RENDER_FULL,
            max_instances: 2,
            max_usd_per_hour: 10_000_000,
            max_total_usd: 2_583_333,
            funding_cap_usd: None,
            idle_shutdown_s: 600,
            max_lifetime_s: 0,
        },
        prop,
    );
    let out = farm_up(&sb, "film", "lab", "render", 1, "60s", &[]);
    let err = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
    assert!(
        err["error"]["message"].as_str().is_some_and(|m| m
            .contains("cloud cumulative spend limit exceeded: $2.583334 required, $2.583333 available")),
        "{prop}: expected cumulative boundary refusal, got {err}"
    );
    assert_eq!(mock.counts().requests, 0, "{prop}: cumulative refusal hit HTTP");
    assert_eq!(
        fs::read(ledger_path(&sb, "lab"))?,
        ledger_before,
        "{prop}: cumulative refusal rewrote ledger"
    );

    // --funding-cap-usd - 1 micro is the effective cap and is refused before
    // any provider call even though raw max_total_usd is much larger.
    write_lab_provider(
        &sb,
        &LabSpec {
            presets: RENDER_FULL,
            max_instances: 2,
            max_usd_per_hour: 10_000_000,
            max_total_usd: 10_000_000,
            funding_cap_usd: Some(2_583_333),
            idle_shutdown_s: 600,
            max_lifetime_s: 0,
        },
        prop,
    );
    let out = farm_up(&sb, "film", "lab", "render", 1, "60s", &[]);
    let err = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
    assert!(
        err["error"]["message"].as_str().is_some_and(|m| m
            .contains("cloud cumulative spend limit exceeded: $2.583334 required, $2.583333 available")),
        "{prop}: expected funding cap boundary refusal, got {err}"
    );
    assert_eq!(mock.counts().requests, 0, "{prop}: funding cap refusal hit HTTP");
    assert_eq!(
        fs::read(ledger_path(&sb, "lab"))?,
        ledger_before,
        "{prop}: funding cap refusal rewrote ledger"
    );
    assert!(
        !sb.config_home.join("baku/workers.json").exists(),
        "{prop}: refused boundaries started a broker"
    );
    assert_eq!(
        mock.counts().create_attempts,
        0,
        "{prop}: refused boundaries attempted creates"
    );

    // Exact equal boundary for all four caps passes admission and reaches the
    // provider, where the injected 403 is the only error.
    write_lab_provider(
        &sb,
        &LabSpec {
            presets: RENDER_FULL,
            max_instances: 1,
            max_usd_per_hour: 2_500_000,
            max_total_usd: 2_583_334,
            funding_cap_usd: Some(2_583_334),
            idle_shutdown_s: 600,
            max_lifetime_s: 0,
        },
        prop,
    );
    mock.lock()
        .create_faults
        .push_back(CreateFault::BeforeCommit(HttpAction::Reply(
            HttpResponse::json(403, &json!({"detail": "forbidden"})),
        )));
    let exact = usd_fixed(2_583_334);
    let out = farm_up(
        &sb,
        "film",
        "lab",
        "render",
        1,
        "60s",
        &["--max-usd", &exact],
    );
    let err = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
    let message = err["error"]["message"].as_str().unwrap_or("");
    assert!(
        message.contains("provider refused create (HTTP 403)"),
        "{prop}: exact equal caps were not admitted: {message}"
    );
    assert!(
        !message.contains("limit exceeded") && !message.contains("--max-usd"),
        "{prop}: a cap rejected the exact equal boundary: {message}"
    );
    assert_redacted(&out, prop);
    let counts = mock.counts();
    assert_eq!(counts.quotes, 1, "{prop}: exact boundary quote count");
    assert_eq!(
        counts.create_attempts, 1,
        "{prop}: exact boundary create attempts"
    );
    assert_eq!(counts.creates, 0, "{prop}: 403 refusal created a pod");
    let ledger = read_ledger(&sb, "lab")?;
    assert_eq!(ledger["provider_id"], json!(pid));
    assert_eq!(ledger["spent_micro"], 0);
    assert_eq!(ledger["instances"], json!([]));
    assert!(no_use_locks(&sb), "{prop}: orphan .use lock after refusal");
    mock.assert_clean(prop);

    // Over-budget fallback SKU: rtx4090 fits, is stocked out, and rtx5090
    // exceeds the active cap so it is never quoted or created.
    let mock2 = CloudMock::new(Api::Custom, bins.clone())?;
    let sb2 = new_cloud_home("t25d-02-fallback", &bins, &mock2)?;
    let _reaper2 = hold_reaper_lock(&sb2, "lab");
    set_quote(&mock2, "rtx4090", 1_200_000);
    set_quote(&mock2, "rtx5090", 2_500_000);
    mock2.stockout_gpu("rtx4090", 400, "no available machines");
    seed_ledger(
        &sb2,
        pid,
        0,
        Vec::new(),
        unix_now().saturating_sub(1),
        prop,
    );

    // Fallback rejected by max_usd_per_hour.
    write_lab_provider(
        &sb2,
        &LabSpec {
            presets: FALLBACK_PRESETS,
            max_instances: 2,
            max_usd_per_hour: 2_000_000,
            max_total_usd: 10_000_000,
            funding_cap_usd: None,
            idle_shutdown_s: 600,
            max_lifetime_s: 0,
        },
        prop,
    );
    let out = farm_up(&sb2, "film", "lab", "rtx4090,rtx5090", 1, "60s", &[]);
    let err = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
    let msg = err["error"]["message"].as_str().unwrap_or("");
    assert!(
        msg.contains("all requested presets exhausted for provider 'lab'"),
        "{prop}: expected exhaustion summary, got {msg}"
    );
    assert!(
        msg.contains("rtx4090: provider refused create (HTTP 400): no available machines"),
        "{prop}: missing rtx4090 refusal detail: {msg}"
    );
    assert!(
        msg.contains("rtx5090: cloud hourly spend limit exceeded: $2.500000 required, $2.000000 available"),
        "{prop}: missing rtx5090 hourly cap refusal: {msg}"
    );
    assert_eq!(mock2.counts().create_attempts, 1);
    assert_eq!(mock2.counts().creates, 0);
    assert_eq!(mock2.attempted_gpus(), vec!["rtx4090".to_owned()]);
    assert_eq!(mock2.lock().quoted_gpus.clone(), vec!["rtx4090".to_owned()]);
    let ledger = read_ledger(&sb2, "lab")?;
    assert_eq!(ledger["instances"], json!([]));
    assert_eq!(ledger["spent_micro"], 0);
    assert!(no_use_locks(&sb2), "{prop}: fallback hourly left .use lock");

    // Fallback rejected by per-request --max-usd.
    write_lab_provider(
        &sb2,
        &LabSpec {
            presets: FALLBACK_PRESETS,
            max_instances: 2,
            max_usd_per_hour: 20_000_000,
            max_total_usd: 50_000_000,
            funding_cap_usd: None,
            idle_shutdown_s: 600,
            max_lifetime_s: 0,
        },
        prop,
    );
    let attempts_before = mock2.attempted_gpus().len();
    let quotes_before = mock2.lock().quoted_gpus.len();
    let request_cap = usd_fixed(1_500_000);
    let out = farm_up(
        &sb2,
        "film",
        "lab",
        "rtx4090,rtx5090",
        1,
        "60s",
        &["--max-usd", &request_cap],
    );
    let err = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
    let msg = err["error"]["message"].as_str().unwrap_or("");
    assert!(
        msg.contains("rtx5090: cloud reservation exceeds --max-usd: $2.583334 required, $1.500000 available"),
        "{prop}: missing rtx5090 request cap refusal: {msg}"
    );
    let attempts = mock2.attempted_gpus();
    assert_eq!(
        attempts[attempts_before..].to_vec(),
        vec!["rtx4090".to_owned()]
    );
    let quoted = mock2.lock().quoted_gpus.clone();
    assert_eq!(
        quoted[quotes_before..].to_vec(),
        vec!["rtx4090".to_owned()]
    );
    assert_eq!(mock2.counts().create_attempts, 2);
    assert_eq!(mock2.counts().creates, 0);
    let ledger = read_ledger(&sb2, "lab")?;
    assert_eq!(ledger["instances"], json!([]));
    assert_eq!(ledger["spent_micro"], 0);

    // Fallback rejected by max_total_usd.
    write_lab_provider(
        &sb2,
        &LabSpec {
            presets: FALLBACK_PRESETS,
            max_instances: 2,
            max_usd_per_hour: 20_000_000,
            max_total_usd: 2_000_000,
            funding_cap_usd: None,
            idle_shutdown_s: 600,
            max_lifetime_s: 0,
        },
        prop,
    );
    let attempts_before = mock2.attempted_gpus().len();
    let quotes_before = mock2.lock().quoted_gpus.len();
    let out = farm_up(&sb2, "film", "lab", "rtx4090,rtx5090", 1, "60s", &[]);
    let err = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
    let msg = err["error"]["message"].as_str().unwrap_or("");
    assert!(
        msg.contains("rtx5090: cloud cumulative spend limit exceeded: $2.583334 required, $2.000000 available"),
        "{prop}: missing rtx5090 cumulative cap refusal: {msg}"
    );
    let attempts = mock2.attempted_gpus();
    assert_eq!(
        attempts[attempts_before..].to_vec(),
        vec!["rtx4090".to_owned()]
    );
    let quoted = mock2.lock().quoted_gpus.clone();
    assert_eq!(
        quoted[quotes_before..].to_vec(),
        vec!["rtx4090".to_owned()]
    );
    assert_eq!(mock2.counts().create_attempts, 3);
    assert_eq!(mock2.counts().creates, 0);
    let ledger = read_ledger(&sb2, "lab")?;
    assert_eq!(ledger["instances"], json!([]));
    assert_eq!(ledger["spent_micro"], 0);
    assert!(no_use_locks(&sb2), "{prop}: fallback total left .use lock");
    assert_all_pods_gone(&mock2, prop);
    mock2.assert_clean(prop);
    Ok(())
}

#[test]
#[ignore = "cloud-mock"]
fn cloud_mock_bb_25d_02_partial_create_refusal_releases_reservation_and_settles() -> Result<()> {
    let prop = "P-BB-25d-02";
    let bins = require_cloud_mock(prop);
    let mock = CloudMock::new(Api::Custom, bins.clone())?;
    let sb = new_cloud_home("t25d-02-partial", &bins, &mock)?;
    let _reaper = hold_reaper_lock(&sb, "lab");
    let pid = "b1c2d3e4f5a6";
    set_quote(&mock, "render", 1);
    mock.set_gpu_capacity("render", 1, 403, "forbidden");
    write_lab_provider(
        &sb,
        &LabSpec {
            presets: RENDER_TINY,
            max_instances: 2,
            max_usd_per_hour: 10,
            max_total_usd: 1000,
            funding_cap_usd: None,
            idle_shutdown_s: 600,
            max_lifetime_s: 0,
        },
        prop,
    );
    seed_ledger(
        &sb,
        pid,
        0,
        Vec::new(),
        unix_now().saturating_sub(1),
        prop,
    );

    let out = farm_up(&sb, "film", "lab", "render", 2, "300s", &[]);
    let err = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
    assert!(
        err["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("provider refused create (HTTP 403): forbidden")),
        "{prop}: expected second-pod refusal, got {err}"
    );
    assert_redacted(&out, prop);
    let counts = mock.counts();
    assert_eq!(counts.create_attempts, 2, "{prop}: create attempts");
    assert_eq!(counts.creates, 1, "{prop}: accepted creates");
    assert_eq!(counts.deletes, 1, "{prop}: sibling cleanup deletes");
    assert!(
        counts.confirmed_404 >= 1,
        "{prop}: sibling termination not confirmed"
    );
    assert_all_pods_gone(&mock, prop);
    let ledger = read_ledger(&sb, "lab")?;
    assert_eq!(ledger["provider_id"], json!(pid));
    assert_eq!(ledger["instances"], json!([]));
    assert_eq!(
        ledger["spent_micro"], 1,
        "{prop}: refused reservation must not be charged and sibling settles to 1 micro"
    );
    // Verify no .use flock remains held after partial refusal (and full
    // unlink is asserted after farm down below).
    assert!(
        no_held_use_locks(&sb),
        "{prop}: .use lock still held after partial refusal"
    );

    let st = farm_status(&sb, "film", "lab", prop);
    assert_eq!(st["instances"], json!([]));
    assert_eq!(st["spent_micro"], 1);
    assert_eq!(st["limits"]["max_instances"], 2);

    let before_down = mock.counts();
    let down = farm_down(&sb, "film", "lab");
    assert_redacted(&down, prop);
    let down_json = ok_json(&down, prop);
    assert_eq!(down_json["instances"], json!([]));
    assert_eq!(down_json["spent_micro"], 1);
    assert_no_provider_mutation(before_down, mock.counts(), prop);
    assert_eq!(
        mock.counts().requests,
        before_down.requests,
        "{prop}: empty farm down issued HTTP requests"
    );
    assert!(no_use_locks(&sb), "{prop}: orphan .use lock after down");
    let ledger = read_ledger(&sb, "lab")?;
    assert_eq!(ledger["instances"], json!([]));
    assert_eq!(ledger["spent_micro"], 1);
    mock.assert_clean(prop);
    Ok(())
}

#[test]
#[ignore = "cloud-mock"]
fn cloud_mock_bb_25d_02_concurrent_farm_up_serializes_caps() -> Result<()> {
    let prop = "P-BB-25d-02";
    let bins = require_cloud_mock(prop);

    let instance_cap = LabSpec {
        presets: RENDER_TINY,
        max_instances: 1,
        max_usd_per_hour: 10,
        max_total_usd: 1000,
        funding_cap_usd: None,
        idle_shutdown_s: 600,
        max_lifetime_s: 0,
    };
    concurrent_case(
        &bins,
        "t25d-02-race-inst",
        &instance_cap,
        "cloud instance limit exceeded",
        prop,
    );

    let budget_cap = LabSpec {
        presets: RENDER_TINY,
        max_instances: 3,
        max_usd_per_hour: 10,
        max_total_usd: 2,
        funding_cap_usd: None,
        idle_shutdown_s: 600,
        max_lifetime_s: 0,
    };
    concurrent_case(
        &bins,
        "t25d-02-race-budget",
        &budget_cap,
        "cloud cumulative spend limit exceeded: $0.000004 required, $0.000002 available",
        prop,
    );
    Ok(())
}

#[test]
#[ignore = "cloud-mock"]
fn cloud_mock_bb_25d_02_multi_pod_reservation_and_settlement_accounting() -> Result<()> {
    let prop = "P-BB-25d-02";
    let bins = require_cloud_mock(prop);
    let mock = CloudMock::new(Api::Custom, bins.clone())?;
    let sb = new_cloud_home("t25d-02-multi", &bins, &mock)?;
    let _reaper = hold_reaper_lock(&sb, "lab");
    let pid = "d1e2f3a4b5c6";
    set_quote(&mock, "render", 1);
    write_lab_provider(
        &sb,
        &LabSpec {
            presets: RENDER_TINY,
            max_instances: 2,
            max_usd_per_hour: 10,
            max_total_usd: 1000,
            funding_cap_usd: None,
            idle_shutdown_s: 600,
            max_lifetime_s: 0,
        },
        prop,
    );
    seed_ledger(
        &sb,
        pid,
        0,
        Vec::new(),
        unix_now().saturating_sub(1),
        prop,
    );
    let ledger_before = fs::read(ledger_path(&sb, "lab"))?;

    let dry = farm_up(&sb, "film", "lab", "render", 2, "60s", &["--dry-run"]);
    let dry_json = ok_json(&dry, prop);
    assert_eq!(dry_json["dry_run"], true);
    assert_eq!(dry_json["provider"], "lab");
    assert_eq!(dry_json["preset"], "render");
    assert_eq!(dry_json["presets"], json!(["render"]));
    assert_eq!(dry_json["new"], 2);
    assert_eq!(dry_json["reusable_if_ready"], 0);
    assert_eq!(dry_json["reservation"]["unit_micro"], 2);
    assert_eq!(dry_json["reservation"]["additional_micro"], 4);
    assert_eq!(dry_json["reservation"]["total_micro"], 4);
    assert_eq!(dry_json["reservation"]["hourly_micro"], 2);
    assert_eq!(dry_json["max_lifetime_s"], 0);
    assert_eq!(
        fs::read(ledger_path(&sb, "lab"))?,
        ledger_before,
        "{prop}: dry-run rewrote ledger"
    );
    assert!(no_use_locks(&sb), "{prop}: dry-run created .use lock");
    assert_eq!(mock.counts().requests, 0, "{prop}: dry-run hit HTTP");

    let up = farm_up(&sb, "film", "lab", "render", 2, "300s", &[]);
    let up_json = ok_json(&up, prop);
    assert_redacted(&up, prop);
    assert_eq!(up_json["provider"], "lab");
    assert_eq!(up_json["created"], 2);
    assert_eq!(up_json["reused"], 0);
    let invites: Vec<String> = up_json["invites"]
        .as_array()
        .expect("invites array")
        .iter()
        .map(|v| v.as_str().expect("invite string").to_owned())
        .collect();
    assert_eq!(invites.len(), 2);
    assert_ne!(invites[0], invites[1]);
    for invite in &invites {
        assert!(
            invite.len() == 32
                && invite
                    .bytes()
                    .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
            "{prop}: invalid invite {invite}"
        );
    }
    let counts = mock.counts();
    assert_eq!(counts.create_attempts, 2, "{prop}: create attempts");
    assert_eq!(counts.creates, 2, "{prop}: creates");
    assert_eq!(mock.active_owned_pods(), 2, "{prop}: active pods");
    assert_eq!(mock.live_worker_pods(), 2, "{prop}: live workers");

    let st = farm_status(&sb, "film", "lab", prop);
    assert_eq!(st["spent_micro"], 0);
    assert_eq!(st["limits"]["max_instances"], 2);
    assert_eq!(st["limits"]["max_total_usd"], "0.001000");
    let rows = st["instances"].as_array().expect("instances array");
    assert_eq!(rows.len(), 2);
    let prefix = format!("ba-{pid}-");
    let mut seen_invites = Vec::new();
    for row in rows {
        assert_eq!(row["preset"], "render");
        assert_eq!(row["session"], "film");
        assert_eq!(row["rate_micro"], 1);
        assert_eq!(row["reserved_micro"], 2);
        assert_eq!(row["expires_at"], 0);
        assert_eq!(row["retiring"], false);
        let tag = row["tag"].as_str().expect("row tag");
        assert!(tag.starts_with(&prefix), "{prop}: tag {tag} prefix");
        assert_eq!(tag.len(), prefix.len() + 16, "{prop}: tag length");
        let id = row["id"].as_str().expect("row provider id");
        assert!(!id.is_empty(), "{prop}: empty provider id");
        let invite = row["invite"].as_str().expect("row invite").to_owned();
        assert!(invites.contains(&invite), "{prop}: status invite mismatch");
        seen_invites.push(invite);
    }
    seen_invites.sort();
    let mut sorted_invites = invites.clone();
    sorted_invites.sort();
    assert_eq!(seen_invites, sorted_invites, "{prop}: status rows");

    let down = farm_down(&sb, "film", "lab");
    let down_json = ok_json(&down, prop);
    assert_redacted(&down, prop);
    assert_eq!(down_json["instances"], json!([]));
    assert_eq!(
        down_json["spent_micro"], 2,
        "{prop}: exact two-pod short-run settlement"
    );
    assert_eq!(mock.counts().deletes, 2, "{prop}: delete count");
    assert!(
        mock.counts().confirmed_404 >= 2,
        "{prop}: termination confirmations"
    );
    assert_all_pods_gone(&mock, prop);
    assert!(no_use_locks(&sb), "{prop}: orphan .use locks after down");
    let ledger = read_ledger(&sb, "lab")?;
    assert_eq!(ledger["provider_id"], json!(pid));
    assert_eq!(ledger["instances"], json!([]));
    assert_eq!(ledger["spent_micro"], 2);
    let after = farm_status(&sb, "film", "lab", prop);
    assert_eq!(after["spent_micro"], 2, "{prop}: status spend mismatch");
    assert_eq!(after["instances"], json!([]));
    mock.assert_clean(prop);
    Ok(())
}

#[test]
#[ignore = "cloud-mock"]
fn cloud_mock_bb_25d_02_cumulative_funding_cap_exhaustion_across_runs() -> Result<()> {
    let prop = "P-BB-25d-02";
    let bins = require_cloud_mock(prop);
    let mock = CloudMock::new(Api::Custom, bins.clone())?;
    let sb = new_cloud_home("t25d-02-funding", &bins, &mock)?;
    let _reaper = hold_reaper_lock(&sb, "lab");
    let pid = "e1f2a3b4c5d6";
    set_quote(&mock, "render", 1);
    write_lab_provider(
        &sb,
        &LabSpec {
            presets: RENDER_TINY,
            max_instances: 2,
            max_usd_per_hour: 10,
            max_total_usd: 1000,
            funding_cap_usd: Some(3),
            idle_shutdown_s: 600,
            max_lifetime_s: 0,
        },
        prop,
    );
    seed_ledger(
        &sb,
        pid,
        0,
        Vec::new(),
        unix_now().saturating_sub(1),
        prop,
    );

    for expected_spent in 1..=2u64 {
        let up = farm_up(&sb, "film", "lab", "render", 1, "300s", &[]);
        let up_json = ok_json(&up, prop);
        assert_eq!(up_json["created"], 1, "{prop}: run {expected_spent} created");
        assert_eq!(
            mock.live_worker_pods(),
            1,
            "{prop}: run {expected_spent} live pods"
        );
        assert_eq!(
            mock.counts().create_attempts,
            expected_spent as usize,
            "{prop}: run {expected_spent} create attempts"
        );
        let down = farm_down(&sb, "film", "lab");
        let down_json = ok_json(&down, prop);
        assert_eq!(
            down_json["instances"],
            json!([]),
            "{prop}: run {expected_spent} down instances"
        );
        assert_eq!(
            down_json["spent_micro"], expected_spent,
            "{prop}: cumulative spend after run {expected_spent}"
        );
        assert_eq!(
            mock.counts().deletes,
            expected_spent as usize,
            "{prop}: deletes after run {expected_spent}"
        );
        assert_all_pods_gone(&mock, prop);
        let ledger = read_ledger(&sb, "lab")?;
        assert_eq!(ledger["spent_micro"], expected_spent);
        assert_eq!(ledger["instances"], json!([]));
    }

    let before = mock.counts();
    let out = farm_up(&sb, "film", "lab", "render", 1, "300s", &[]);
    let err = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
    let message = err["error"]["message"].as_str().unwrap_or("");
    assert!(
        message.contains("cloud cumulative spend limit exceeded: $0.000004 required, $0.000003 available"),
        "{prop}: expected funding cap exhaustion, got {message}"
    );
    let after = mock.counts();
    assert_eq!(
        after.requests, before.requests,
        "{prop}: over-budget refusal hit HTTP"
    );
    assert_eq!(after.create_attempts, 2, "{prop}: over-budget create attempts");
    assert_eq!(after.creates, 2);
    assert_eq!(mock.active_owned_pods(), 0, "{prop}: over-budget launched pod");
    let ledger = read_ledger(&sb, "lab")?;
    assert_eq!(ledger["instances"], json!([]));
    assert_eq!(ledger["spent_micro"], 2);
    assert!(no_use_locks(&sb), "{prop}: orphan .use lock");

    let st = farm_status(&sb, "film", "lab", prop);
    assert_eq!(st["spent_micro"], 2);
    assert_eq!(st["instances"], json!([]));
    assert_eq!(
        st["limits"]["max_total_usd"], "0.001000",
        "{prop}: raw status limit"
    );
    let show_out = sb.ba(&["--session", "film", "farm", "provider", "show", "lab"])?;
    let show = ok_json(&show_out, prop);
    assert_eq!(show["funding_cap_usd"], "0.000003");
    assert_eq!(show["limits"]["max_total_usd"], "0.001000");
    assert_eq!(show["funding_project"], "isolated");
    assert_eq!(show["presets"]["render"]["max_usd_per_hour"], "0.000001");
    mock.assert_clean(prop);
    Ok(())
}

#[test]
#[ignore = "cloud-mock"]
fn cloud_mock_bb_25d_02_corrupt_ledger_blocks_live_create_and_recovers() -> Result<()> {
    let prop = "P-BB-25d-02";
    let bins = require_cloud_mock(prop);
    let mock = CloudMock::new(Api::Custom, bins.clone())?;
    let sb = new_cloud_home("t25d-02-corrupt", &bins, &mock)?;
    let _reaper = hold_reaper_lock(&sb, "lab");
    let pid = "f1a2b3c4d5e6";
    set_quote(&mock, "render", 1);
    write_lab_provider(
        &sb,
        &LabSpec {
            presets: RENDER_TINY,
            max_instances: 2,
            max_usd_per_hour: 10,
            max_total_usd: 1000,
            funding_cap_usd: None,
            idle_shutdown_s: 600,
            max_lifetime_s: 0,
        },
        prop,
    );
    seed_ledger(
        &sb,
        pid,
        0,
        Vec::new(),
        unix_now().saturating_sub(1),
        prop,
    );

    let up = farm_up(&sb, "film", "lab", "render", 1, "600s", &[]);
    let up_json = ok_json(&up, prop);
    assert_eq!(up_json["created"], 1);
    assert_eq!(mock.active_owned_pods(), 1);
    assert_eq!(mock.live_worker_pods(), 1);
    assert!(
        !mock.all_recorded_pids_dead(),
        "{prop}: live worker pid already dead"
    );
    let good_bytes = fs::read(ledger_path(&sb, "lab"))?;
    let good_ledger = read_ledger(&sb, "lab")?;
    let rows = good_ledger["instances"].as_array().expect("rows");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["reserved_micro"], 2);
    assert_eq!(good_ledger["spent_micro"], 0);
    assert_eq!(good_ledger["provider_id"], json!(pid));

    let payload = serde_json::to_vec(&good_ledger)?;
    let mut wrong_provider = payload.clone();
    wrong_provider.extend_from_slice(&ledger_checksum("other-provider", &payload));
    let mut wrong_version_ledger = good_ledger.clone();
    wrong_version_ledger["version"] = json!(2);
    let wrong_version_payload = serde_json::to_vec(&wrong_version_ledger)?;
    let mut wrong_version = wrong_version_payload.clone();
    wrong_version.extend_from_slice(&ledger_checksum("lab", &wrong_version_payload));
    let mut extra_ledger = good_ledger.clone();
    extra_ledger["unexpected_field"] = json!(true);
    let extra_payload = serde_json::to_vec(&extra_ledger)?;
    let mut extra_field = extra_payload.clone();
    extra_field.extend_from_slice(&ledger_checksum("lab", &extra_payload));
    let mut bitflip_payload = good_bytes.clone();
    let mid = bitflip_payload.len() / 2;
    bitflip_payload[mid] ^= 0x01;
    let mut bitflip_checksum = good_bytes.clone();
    let last = bitflip_checksum.len() - 1;
    bitflip_checksum[last] ^= 0x80;
    let raw_variants = vec![
        ("empty", Vec::new()),
        ("truncated-10", good_bytes[..10].to_vec()),
        ("bitflip-payload", bitflip_payload),
        ("bitflip-checksum", bitflip_checksum),
        ("wrong-provider-checksum", wrong_provider),
        ("wrong-version", wrong_version),
        ("extra-field", extra_field),
        ("mode-0644", good_bytes.clone()),
    ];
    for (label, bytes) in raw_variants {
        let path = write_ledger_bytes(&sb, "lab", &bytes)?;
        if label == "mode-0644" {
            fs::set_permissions(&path, fs::Permissions::from_mode(0o644))?;
        }
        assert_eq!(fs::read(&path)?, bytes, "{prop} {label}: planted bytes");
        let before = mock.counts();
        let out = farm_up(&sb, "film", "lab", "render", 1, "600s", &[]);
        let err = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
        let message = err["error"]["message"].as_str().unwrap_or("");
        assert!(
            message.contains("invalid cloud farm ledger"),
            "{prop} {label}: expected corrupt ledger error, got {message}"
        );
        assert_no_provider_mutation(before, mock.counts(), prop);
        assert_eq!(
            fs::read(&path)?,
            bytes,
            "{prop} {label}: corrupt ledger was overwritten"
        );
        if label == "mode-0644" {
            assert_eq!(
                fs::metadata(&path)?.permissions().mode() & 0o777,
                0o644,
                "{prop}: corrupt ledger mode changed"
            );
        }
        assert_eq!(mock.active_owned_pods(), 1, "{prop} {label}: live pod lost");
        assert_eq!(mock.live_worker_pods(), 1, "{prop} {label}: worker lost");
    }

    // Lifecycle verbs also refuse a corrupt ledger without touching the pod.
    let mut corrupt_checksum = good_bytes.clone();
    let last = corrupt_checksum.len() - 1;
    corrupt_checksum[last] ^= 0x80;
    write_ledger_bytes(&sb, "lab", &corrupt_checksum)?;
    let before = mock.counts();
    let checks: [&[&str]; 3] = [
        &["--session", "film", "farm", "status", "--provider", "lab"],
        &["--session", "film", "farm", "down", "--provider", "lab"],
        &[
            "--session",
            "film",
            "farm",
            "reconcile",
            "--provider",
            "lab",
        ],
    ];
    for args in checks {
        let out = sb.ba(args)?;
        let err = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
        assert!(
            err["error"]["message"]
                .as_str()
                .is_some_and(|m| m.contains("invalid cloud farm ledger")),
            "{prop}: lifecycle verb must reject corrupt ledger: {err}"
        );
        assert_no_provider_mutation(before, mock.counts(), prop);
        assert_eq!(
            fs::read(ledger_path(&sb, "lab"))?,
            corrupt_checksum,
            "{prop}: lifecycle verb overwrote corrupt ledger"
        );
        assert_eq!(mock.active_owned_pods(), 1, "{prop}: live pod lost");
        assert_eq!(mock.live_worker_pods(), 1, "{prop}: worker lost");
        assert!(
            !mock.all_recorded_pids_dead(),
            "{prop}: live worker pid died during corrupt refusal"
        );
    }

    // Symlinked ledger path is rejected without touching the target.
    let decoy = sb.write_file("decoy-ledger.bin", b"not a cloud farm ledger")?;
    let ledger_path_now = ledger_path(&sb, "lab");
    fs::remove_file(&ledger_path_now)?;
    symlink(&decoy, &ledger_path_now)?;
    let target_before = fs::read_link(&ledger_path_now)?;
    let decoy_before = fs::read(&decoy)?;
    let before = mock.counts();
    let out = farm_up(&sb, "film", "lab", "render", 1, "600s", &[]);
    let err = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
    assert!(
        err["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("invalid cloud farm ledger")),
        "{prop}: symlink ledger must be rejected: {err}"
    );
    assert_no_provider_mutation(before, mock.counts(), prop);
    let meta = fs::symlink_metadata(&ledger_path_now)?;
    assert!(meta.file_type().is_symlink(), "{prop}: symlink replaced");
    assert_eq!(fs::read_link(&ledger_path_now)?, target_before);
    assert_eq!(fs::read(&decoy)?, decoy_before, "{prop}: symlink target changed");
    assert_eq!(mock.active_owned_pods(), 1, "{prop}: live pod lost on symlink");
    assert_eq!(mock.live_worker_pods(), 1, "{prop}: worker lost on symlink");

    // Restoring the exact valid backup lets farm down clean the live pod.
    write_ledger_bytes(&sb, "lab", &good_bytes)?;
    let restored = read_ledger(&sb, "lab")?;
    assert_eq!(restored["provider_id"], json!(pid));
    assert_eq!(restored["instances"].as_array().map(Vec::len), Some(1));
    let down = farm_down(&sb, "film", "lab");
    assert_redacted(&down, prop);
    let down_json = ok_json(&down, prop);
    assert_eq!(down_json["instances"], json!([]));
    assert_eq!(
        down_json["spent_micro"], 1,
        "{prop}: recovered live pod settlement"
    );
    assert_eq!(mock.counts().deletes, 1, "{prop}: recovered delete count");
    assert!(
        mock.counts().confirmed_404 >= 1,
        "{prop}: recovered delete unconfirmed"
    );
    assert_all_pods_gone(&mock, prop);
    assert!(no_use_locks(&sb), "{prop}: orphan .use lock after recovery");
    let ledger = read_ledger(&sb, "lab")?;
    assert_eq!(ledger["instances"], json!([]));
    assert_eq!(ledger["spent_micro"], 1);
    mock.assert_clean(prop);
    Ok(())
}

#[test]
#[ignore = "known-bug: crates/ba-supervisor/src/farm/cloud.rs:496-515 Store::open creates a fresh Ledger with zero spent_micro and new provider_id when ledger-<name>.bin is deleted, with no provider-config binding check (requires BA_TEAR_CLOUD_BIN_DIR)"]
fn p_bb_25d_02_known_bug_deleted_ledger_refuses_silent_budget_reset() -> Result<()> {
    let prop = "P-BB-25d-02";
    let bins = require_cloud_mock(prop);
    let mock = CloudMock::new(Api::Custom, bins.clone())?;
    let sb = new_cloud_home("t25d-02-deleted", &bins, &mock)?;
    let _reaper = hold_reaper_lock(&sb, "lab");
    let pid = "a6b5c4d3e2f1";
    set_quote(&mock, "render", 1);
    write_lab_provider(
        &sb,
        &LabSpec {
            presets: RENDER_TINY,
            max_instances: 2,
            max_usd_per_hour: 10,
            max_total_usd: 2,
            funding_cap_usd: None,
            idle_shutdown_s: 600,
            max_lifetime_s: 0,
        },
        prop,
    );
    seed_ledger(
        &sb,
        pid,
        0,
        Vec::new(),
        unix_now().saturating_sub(1),
        prop,
    );

    let up = farm_up(&sb, "film", "lab", "render", 1, "300s", &[]);
    assert_eq!(ok_json(&up, prop)["created"], 1, "{prop}: first run created");
    let down = farm_down(&sb, "film", "lab");
    assert_eq!(ok_json(&down, prop)["spent_micro"], 1, "{prop}: first run spend");
    assert_eq!(mock.counts().create_attempts, 1);
    assert_eq!(mock.active_owned_pods(), 0);

    fs::remove_file(ledger_path(&sb, "lab"))?;
    let before = mock.counts();
    let out = farm_up(&sb, "film", "lab", "render", 1, "300s", &[]);
    let err = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
    assert!(
        err["error"]["message"]
            .as_str()
            .is_some_and(|m| !m.is_empty()),
        "{prop}: deleting the ledger must be refused cleanly, got {err}"
    );
    if let Ok(ledger) = read_ledger(&sb, "lab") {
        assert_eq!(
            ledger["provider_id"],
            json!(pid),
            "{prop}: deleting the ledger reset provider identity"
        );
    }
    assert_eq!(
        mock.counts().create_attempts,
        before.create_attempts,
        "{prop}: deleted ledger triggered a new provider create"
    );
    assert_eq!(
        mock.active_owned_pods(),
        0,
        "{prop}: deleted ledger launched a pod"
    );
    Ok(())
}

#[test]
fn p_bb_25d_02_pbt_multistep_ledger_cap_boundaries() {
    let prop = "P-BB-25d-02";
    let sb = Sandbox::new("t25d-02-pbt").expect("sandbox");
    let pid = "0a1b2c3d4e5f";
    let base_rate = 2_500_000u64;

    // Huge spent balance overflows reservation arithmetic without panicking
    // or rewriting the seeded ledger.
    write_lab_provider(
        &sb,
        &LabSpec {
            presets: RENDER_FULL,
            max_instances: 4,
            max_usd_per_hour: 999_999_999_999_999,
            max_total_usd: 999_999_999_999_999,
            funding_cap_usd: None,
            idle_shutdown_s: 600,
            max_lifetime_s: 0,
        },
        prop,
    );
    seed_ledger(
        &sb,
        pid,
        u64::MAX,
        Vec::new(),
        unix_now().saturating_sub(1),
        prop,
    );
    let overflow_bytes = fs::read(ledger_path(&sb, "lab")).expect("overflow ledger bytes");
    let out = farm_up(&sb, "film", "lab", "render", 1, "60s", &["--dry-run"]);
    let err = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
    assert!(
        err["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("cloud reservation arithmetic overflow")),
        "{prop}: expected overflow refusal, got {err}"
    );
    assert_eq!(
        fs::read(ledger_path(&sb, "lab")).expect("ledger read"),
        overflow_bytes,
        "{prop}: overflow refusal rewrote ledger"
    );
    assert!(no_use_locks(&sb), "{prop}: overflow refusal created .use lock");

    // A huge existing reservation also overflows total arithmetic.
    let now = unix_now();
    let mut huge_row = instance_row(
        pid,
        "0000000000000001",
        "00000000000000000000000000000001",
        Some("lease-huge"),
        "other",
        "render",
        base_rate,
        now,
        false,
    );
    huge_row["reserved_micro"] = json!(u64::MAX);
    seed_ledger(&sb, pid, 0, vec![huge_row], now.saturating_sub(5), prop);
    let overflow_row_bytes = fs::read(ledger_path(&sb, "lab")).expect("overflow ledger bytes");
    let out = farm_up(&sb, "film", "lab", "render", 1, "60s", &["--dry-run"]);
    let err = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
    assert!(
        err["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("cloud reservation arithmetic overflow")),
        "{prop}: expected row overflow refusal, got {err}"
    );
    assert_eq!(
        fs::read(ledger_path(&sb, "lab")).expect("ledger read"),
        overflow_row_bytes,
        "{prop}: row overflow rewrote ledger"
    );

    // Malformed --max-usd inputs (negative, NaN, exponent, trailing dot,
    // too many fraction digits, too many whole digits) are refused cleanly.
    seed_ledger(
        &sb,
        pid,
        0,
        Vec::new(),
        unix_now().saturating_sub(1),
        prop,
    );
    let clean_bytes = fs::read(ledger_path(&sb, "lab")).expect("clean ledger bytes");
    for bad in ["-1", "NaN", "1e3", "12.", "0.0000001", "1000000000"] {
        let out = farm_up(
            &sb,
            "film",
            "lab",
            "render",
            1,
            "60s",
            &["--max-usd", bad, "--dry-run"],
        );
        let err = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
        assert!(
            err["error"]["message"]
                .as_str()
                .is_some_and(|m| m.contains("expected decimal USD")),
            "{prop}: expected decimal USD refusal for {bad}, got {err}"
        );
        assert_eq!(
            fs::read(ledger_path(&sb, "lab")).expect("ledger read"),
            clean_bytes,
            "{prop}: invalid --max-usd {bad} rewrote ledger"
        );
    }
    let huge_cap = usd_fixed(999_999_999_999_999);
    let out = farm_up(
        &sb,
        "film",
        "lab",
        "render",
        1,
        "60s",
        &["--max-usd", &huge_cap, "--dry-run"],
    );
    let v = ok_json(&out, prop);
    let expected_unit = charge_micro(base_rate, 3600);
    assert_eq!(v["new"], 1);
    assert_eq!(v["reservation"]["unit_micro"], expected_unit);
    assert_eq!(v["reservation"]["additional_micro"], expected_unit);
    assert_eq!(
        fs::read(ledger_path(&sb, "lab")).expect("ledger read"),
        clean_bytes,
        "{prop}: huge cap dry-run rewrote ledger"
    );
    assert!(no_use_locks(&sb), "{prop}: dry-run created .use lock");

    // Multi-row ledger states against the independent charge oracle.
    // flags bit0: 1 = exact instance capacity, 0 = one short;
    // flags bit1: 1 = finite 1800s lifetime, 0 = unbounded;
    // flags bit2: 1 = enforce via funding_cap_usd below raw max_total_usd.
    bb_property(
        "P-BB-25d-02",
        10,
        gens::tuple((
            gens::u64_range(0..=5_000_000),
            gens::i32_range(0..=2),
            gens::i32_range(1..=3),
            gens::i32_range(0..=2),
            gens::i32_range(-2..=2),
            gens::i32_range(-2..=2),
            gens::i32_range(-2..=2),
            gens::u8_range(0..=7),
        )),
        |_cx,
         (
            spent_micro,
            rows,
            count,
            rate_idx,
            hourly_delta,
            total_delta,
            max_usd_delta,
            flags,
        )| {
            let rate = match rate_idx {
                0 => 10_000u64,
                1 => 500_000u64,
                _ => 2_500_000u64,
            };
            let now = unix_now();
            let lifetime = if (flags & 2) != 0 { 1800u64 } else { 0u64 };
            let reserve_s = if lifetime == 0 { 3600 } else { lifetime };
            let unit = charge_micro(rate, reserve_s);
            let count_u64 = count as u64;
            let rows_u64 = rows as u64;
            let additional = unit * count_u64;
            let row_rate = 1_000_000u64;
            let row_reserved = charge_micro(row_rate, 3600);
            let required_hourly = rate * count_u64 + rows_u64 * row_rate;
            let required_total = spent_micro + additional + rows_u64 * row_reserved;
            let instant_delta = if (flags & 1) != 0 { 0 } else { -1 };
            let max_instances = (rows + count + instant_delta).max(1) as u32;
            let max_hourly = (required_hourly as i64 + i64::from(hourly_delta)).max(1) as u64;
            let effective_total =
                (required_total as i64 + i64::from(total_delta)).max(1) as u64;
            let max_usd = (additional as i64 + i64::from(max_usd_delta)).max(1) as u64;
            let use_funding = (flags & 4) != 0;
            let raw_total = if use_funding {
                effective_total + 5_000_000
            } else {
                effective_total
            };
            let instances: Vec<Value> = (0..rows)
                .map(|idx| {
                    let suffix = format!("{idx:016x}");
                    let invite_seq = idx + 1;
                    let invite = format!("{invite_seq:032x}");
                    let id = format!("lease-{idx}");
                    instance_row(
                        pid,
                        &suffix,
                        &invite,
                        Some(&id),
                        "other",
                        "render",
                        row_rate,
                        now,
                        idx == 1,
                    )
                })
                .collect();
            let presets = [("render", "render", rate)];
            write_lab_provider(
                &sb,
                &LabSpec {
                    presets: &presets,
                    max_instances,
                    max_usd_per_hour: max_hourly,
                    max_total_usd: raw_total,
                    funding_cap_usd: use_funding.then_some(effective_total),
                    idle_shutdown_s: 600,
                    max_lifetime_s: lifetime,
                },
                prop,
            );
            seed_ledger(
                &sb,
                pid,
                spent_micro,
                instances,
                now.saturating_sub(5),
                prop,
            );
            let seeded = fs::read(ledger_path(&sb, "lab")).expect("seeded ledger");
            let count_s = count.to_string();
            let max_usd_s = usd_fixed(max_usd);
            let out = sb
                .ba(&[
                    "--session",
                    "film",
                    "farm",
                    "up",
                    "--provider",
                    "lab",
                    "--preset",
                    "render",
                    "--count",
                    &count_s,
                    "--keep-warm",
                    "60s",
                    "--max-usd",
                    &max_usd_s,
                    "--dry-run",
                ])
                .expect("dry-run farm up");
            let reason = if rows + count > max_instances as i32 {
                Some(("cloud instance limit exceeded", 0u64, 0u64))
            } else if required_hourly > max_hourly {
                Some((
                    "cloud hourly spend limit exceeded",
                    required_hourly,
                    max_hourly,
                ))
            } else if required_total > effective_total {
                Some((
                    "cloud cumulative spend limit exceeded",
                    required_total,
                    effective_total,
                ))
            } else if additional > max_usd {
                Some((
                    "cloud reservation exceeds --max-usd",
                    additional,
                    max_usd,
                ))
            } else {
                None
            };
            if let Some((fragment, required, cap)) = reason {
                let err = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
                let message = err["error"]["message"].as_str().unwrap_or("");
                prop_assert!(
                    message.contains(fragment),
                    "P-BB-25d-02: expected {fragment}, got {message}"
                );
                if required != 0 || cap != 0 {
                    let required_text = usd_fixed(required);
                    let cap_text = usd_fixed(cap);
                    let exact = format!("${required_text} required, ${cap_text} available");
                    prop_assert!(
                        message.contains(&exact),
                        "P-BB-25d-02: expected {exact}, got {message}"
                    );
                }
            } else {
                let value = ok_json(&out, prop);
                prop_assert_eq!(value["dry_run"].as_bool(), Some(true), "P-BB-25d-02");
                prop_assert_eq!(
                    value["new"].as_i64(),
                    Some(i64::from(count)),
                    "P-BB-25d-02"
                );
                prop_assert_eq!(
                    value["reusable_if_ready"].as_i64(),
                    Some(0),
                    "P-BB-25d-02"
                );
                prop_assert_eq!(
                    value["reservation"]["unit_micro"].as_u64(),
                    Some(unit),
                    "P-BB-25d-02"
                );
                prop_assert_eq!(
                    value["reservation"]["additional_micro"].as_u64(),
                    Some(additional),
                    "P-BB-25d-02"
                );
                prop_assert_eq!(
                    value["reservation"]["total_micro"].as_u64(),
                    Some(required_total),
                    "P-BB-25d-02"
                );
                prop_assert_eq!(
                    value["reservation"]["hourly_micro"].as_u64(),
                    Some(required_hourly),
                    "P-BB-25d-02"
                );
                prop_assert_eq!(
                    value["max_lifetime_s"].as_u64(),
                    Some(lifetime),
                    "P-BB-25d-02"
                );
            }
            prop_assert_eq!(
                fs::read(ledger_path(&sb, "lab")).expect("ledger after"),
                seeded,
                "P-BB-25d-02"
            );
            prop_assert!(
                no_use_locks(&sb),
                "P-BB-25d-02: dry-run left a .use lock"
            );
        },
    )
    .check();
}
