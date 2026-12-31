//! T25-deep cloud-mock tests: multi-SKU ordered preset fallback, partial
//! capacity splits, provider wire contracts, region/volume placement, staged
//! remote `ba run` scale-out, and a fallback-chain property test.
//!
//! Loopback provider stand-in only; zero real cloud calls.

use crate::farm_deep_common::cloud_mock::*;
use crate::farm_deep_common::*;
use anyhow::Result;
use ba_tear_bb::mock_http::{HttpAction, HttpResponse};
use ba_tear_bb::oracles::read_image;
use ba_tear_bb::{Bins, bb_property, require_cloud_mock};
use serde_json::json;
use std::path::Path;
use std::time::Duration;
use tear_pbt::prelude::*;

const RTX_5090: &str = "NVIDIA GeForce RTX 5090";
const RTX_4090: &str = "NVIDIA GeForce RTX 4090";
const L40S_SKU: &str = "NVIDIA L40S";

fn assert_png(path: &Path, width: u32, height: u32, prop: &str) {
    let img = read_image(path)
        .unwrap_or_else(|e| panic!("{prop}: {} is not a valid PNG: {e:#}", path.display()));
    assert_eq!(
        (img.width, img.height),
        (width, height),
        "{prop}: {} dimensions",
        path.display()
    );
    assert!(
        img.mean_luma > 0.0,
        "{prop}: {} is blank/black (mean_luma={})",
        path.display(),
        img.mean_luma
    );
    assert!(
        img.non_black_frac > 0.0,
        "{prop}: {} is all black",
        path.display()
    );
}

fn owned_gpus(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| (*s).to_owned()).collect()
}

fn assert_rejected_before_http(
    sb: &ba_tear_bb::Sandbox,
    mock: &CloudMock,
    flags: &[&str],
    needle: &str,
    prop: &str,
) {
    let mut args = vec![
        "farm",
        "up",
        "--provider",
        "lab",
        "--preset",
        "rtx4090",
        "--count",
        "1",
        "--keep-warm",
        "60s",
    ];
    args.extend_from_slice(flags);
    let out = sb
        .ba_session("film", &args)
        .expect("run farm up with conflicting flags");
    let err = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
    let msg = err
        .pointer("/error/message")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    assert!(
        msg.contains(needle),
        "{prop}: expected {needle:?} in error message, got {msg:?}"
    );
    assert_redacted(&out, prop);
    assert_eq!(
        mock.counts().requests,
        0,
        "{prop}: rejected placement flags contacted the provider"
    );
    assert_eq!(
        mock.counts().creates,
        0,
        "{prop}: rejected placement flags created a pod"
    );
    assert_eq!(
        mock.active_owned_pods(),
        0,
        "{prop}: rejected placement flags left a pod alive"
    );
}

/// Ordered three-SKU fallback: quote miss on RTX 5090, capacity refusal on
/// RTX 4090, RTX L40S boots a real loopback pod and renders three frames, then
/// the one-shot lease auto-retires to zero pods and an empty ledger.
#[test]
#[ignore = "cloud-mock"]
fn cloud_mock_bb_25d_01_three_sku_fallback_full_render_and_teardown() -> Result<()> {
    let prop = "P-BB-25D-01-T1";
    let bins = require_cloud_mock(prop);
    let mock = CloudMock::new(Api::Runpod, bins.clone())?;
    let mut sb = new_cloud_home("t25d-01-chain", &bins, &mock)?;
    sb.timeout = Duration::from_secs(180);
    let installed = install_lab(&sb, Api::Runpod, &["--max-instances", "3"], prop);
    assert_eq!(installed["installed"], "lab", "{prop}: {installed}");

    let script = sb.write_file("scene.blood", ANIM_CUBE_BLOOD)?;
    let build = sb.run_blood_file("film", &script, &["--no-qa"])?;
    assert!(
        build.success(),
        "{prop}: local scene build failed: {}",
        build.summary()
    );

    mock.set_quote_mode(RTX_5090, QuoteMode::Unavailable);
    mock.stockout_gpu(RTX_4090, 409, "out of stock capacity for RTX 4090");

    let out_dir = sb.work_dir.join("frames");
    let out_s = path_str(&out_dir);
    let render = sb.ba_session(
        "film",
        &[
            "render.sequence",
            "--provider",
            "lab",
            "--preset",
            "rtx5090,rtx4090,l40s",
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
            "3",
            "--samples",
            "1",
            "--out_dir",
            &out_s,
        ],
    )?;
    assert_redacted(&render, prop);
    let render_json = ok_json(&render, prop);
    assert_eq!(
        render_json["frames_rendered"], 3,
        "{prop}: render JSON: {render_json}"
    );
    for frame in 1u32..=3 {
        assert_png(&out_dir.join(format!("frame_{frame:04}.png")), 64, 36, prop);
    }

    let warnings: Vec<&str> = render
        .stderr
        .lines()
        .filter(|line| line.starts_with("warning: preset_fallback"))
        .collect();
    assert_eq!(
        warnings.len(),
        2,
        "{prop}: expected two fallback warnings: {}",
        render.stderr
    );
    assert!(
        warnings[0].contains("provider=lab from=rtx5090 to=rtx4090"),
        "{prop}: first fallback order: {}",
        warnings[0]
    );
    assert!(
        warnings[0].contains("provider offer does not match requested hardware or units"),
        "{prop}: quote-miss reason: {}",
        warnings[0]
    );
    assert!(
        warnings[1].contains("provider=lab from=rtx4090 to=l40s"),
        "{prop}: second fallback order: {}",
        warnings[1]
    );
    assert!(
        warnings[1]
            .contains("provider refused create (HTTP 409): out of stock capacity for RTX 4090"),
        "{prop}: capacity refusal reason: {}",
        warnings[1]
    );

    assert_eq!(
        mock.quoted_gpus(),
        owned_gpus(&[RTX_5090, RTX_4090, L40S_SKU]),
        "{prop}: exact quote order"
    );
    assert_eq!(
        mock.attempted_gpus(),
        owned_gpus(&[RTX_4090, L40S_SKU]),
        "{prop}: exact create attempt order"
    );
    let records = mock.create_records();
    assert_eq!(records.len(), 2, "{prop}: create records");
    assert_eq!(records[0].gpu, RTX_4090, "{prop}: first create SKU");
    assert!(records[0].id.is_none(), "{prop}: refused create has no id");
    assert_eq!(records[1].gpu, L40S_SKU, "{prop}: winning create SKU");
    assert!(records[1].id.is_some(), "{prop}: accepted create id");
    assert_eq!(records[1].body["gpu"]["id"], L40S_SKU, "{prop}: wire gpu");
    assert_eq!(records[1].body["disk"], 50, "{prop}: wire disk");
    assert!(
        records[1].body.get("mounts").is_none(),
        "{prop}: no volume mount without --cloud-volume"
    );
    assert!(
        records[1].body.get("stopAt").is_none(),
        "{prop}: unbounded lifetime must omit stopAt"
    );

    let counts = mock.counts();
    assert_eq!(counts.creates, 1, "{prop}: accepted creates");
    assert_eq!(counts.deletes, 1, "{prop}: retired deletes");
    assert_eq!(mock.active_owned_pods(), 0, "{prop}: pods after render");
    assert_eq!(
        mock.live_worker_pods(),
        0,
        "{prop}: live workers after render"
    );
    assert!(
        mock.all_recorded_pids_dead(),
        "{prop}: worker PID still alive"
    );

    let ledger = read_ledger(&sb, "lab")?;
    assert_eq!(ledger["instances"], json!([]), "{prop}: ledger instances");
    assert!(
        ledger["spent_micro"].as_u64().is_some_and(|s| s > 0),
        "{prop}: settled spend: {ledger}"
    );
    let status = farm_status(&sb, "film", "lab", prop);
    assert_eq!(status["instances"], json!([]), "{prop}: status instances");
    assert!(
        status["spent_micro"].as_u64().is_some_and(|s| s > 0),
        "{prop}: status spent: {status}"
    );

    let down = farm_down(&sb, "film", "lab");
    assert_redacted(&down, prop);
    let down_json = ok_json(&down, prop);
    assert_eq!(down_json["instances"], json!([]), "{prop}: down instances");
    assert_eq!(mock.counts().deletes, 1, "{prop}: no extra deletes");
    assert!(no_use_locks(&sb), "{prop}: orphan .use lock after down");
    mock.assert_clean(prop);
    sb.shutdown_session("film");
    Ok(())
}

/// Partial multi-SKU capacity: with count 2 and one live RTX 5090 allowed, the
/// first pod lands on RTX 5090 and the second falls back to RTX 4090. A
/// six-frame cloud-only render reuses both warm pods without new creates, and
/// farm down retires both to zero pods and dead worker PIDs.
#[test]
#[ignore = "cloud-mock"]
fn cloud_mock_bb_25d_01_partial_capacity_splits_across_skus_and_renders() -> Result<()> {
    let prop = "P-BB-25D-01-T2";
    let bins = require_cloud_mock(prop);
    let mock = CloudMock::new(Api::Runpod, bins.clone())?;
    let mut sb = new_cloud_home("t25d-01-partial", &bins, &mock)?;
    sb.timeout = Duration::from_secs(240);
    let installed = install_lab(&sb, Api::Runpod, &["--max-instances", "3"], prop);
    assert_eq!(installed["installed"], "lab", "{prop}: {installed}");

    let script = sb.write_file("scene.blood", ANIM_CUBE_BLOOD)?;
    let build = sb.run_blood_file("film", &script, &["--no-qa"])?;
    assert!(
        build.success(),
        "{prop}: local scene build failed: {}",
        build.summary()
    );
    mock.set_gpu_capacity(RTX_5090, 1, 503, "no available instances");

    let up = farm_up(&sb, "film", "lab", "rtx5090,rtx4090,l40s", 2, "300s", &[]);
    assert_redacted(&up, prop);
    let up_json = ok_json(&up, prop);
    assert_eq!(up_json["provider"], "lab", "{prop}: {up_json}");
    assert_eq!(up_json["created"], 2, "{prop}: {up_json}");
    assert_eq!(up_json["reused"], 0, "{prop}: {up_json}");
    assert_eq!(
        up_json["presets"],
        json!(["rtx5090", "rtx4090"]),
        "{prop}: provisioned preset order: {up_json}"
    );
    let invites = up_json["invites"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: invites: {up_json}"));
    assert_eq!(invites.len(), 2, "{prop}: invite count");
    for (i, invite) in invites.iter().enumerate() {
        let s = invite
            .as_str()
            .unwrap_or_else(|| panic!("{prop}: invite {i} not a string: {up_json}"));
        assert!(is_lower_hex(s, 32), "{prop}: invite {i} not 32-hex: {s}");
    }
    assert_ne!(invites[0], invites[1], "{prop}: invites must be distinct");
    assert!(
        up.stderr
            .contains("preset_fallback provider=lab from=rtx5090 to=rtx4090"),
        "{prop}: missing fallback warning: {}",
        up.stderr
    );
    assert!(
        up.stderr
            .contains("provider refused create (HTTP 503): no available instances"),
        "{prop}: missing capacity reason: {}",
        up.stderr
    );

    assert_eq!(
        mock.quoted_gpus(),
        owned_gpus(&[RTX_5090, RTX_5090, RTX_4090]),
        "{prop}: quote order"
    );
    assert_eq!(
        mock.attempted_gpus(),
        owned_gpus(&[RTX_5090, RTX_5090, RTX_4090]),
        "{prop}: create attempt order"
    );
    let records = mock.create_records();
    assert_eq!(records.len(), 3, "{prop}: create records");
    assert_eq!(records[0].gpu, RTX_5090, "{prop}: first pod SKU");
    assert!(records[0].id.is_some(), "{prop}: first pod accepted");
    assert_eq!(records[1].gpu, RTX_5090, "{prop}: second attempt SKU");
    assert!(records[1].id.is_none(), "{prop}: second attempt refused");
    assert_eq!(records[2].gpu, RTX_4090, "{prop}: fallback pod SKU");
    assert!(records[2].id.is_some(), "{prop}: fallback pod accepted");
    assert_eq!(mock.counts().creates, 2, "{prop}: creates after up");
    assert_eq!(mock.counts().deletes, 0, "{prop}: deletes after up");
    assert_eq!(mock.active_owned_pods(), 2, "{prop}: active pods after up");
    assert_eq!(mock.live_worker_pods(), 2, "{prop}: live workers after up");

    let status = farm_status(&sb, "film", "lab", prop);
    let instances = status["instances"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: instances: {status}"));
    assert_eq!(instances.len(), 2, "{prop}: status instances: {status}");
    let mut presets: Vec<String> = instances
        .iter()
        .map(|row| {
            assert_eq!(row["retiring"], false, "{prop}: row retiring: {row}");
            assert!(row["id"].as_str().is_some(), "{prop}: row id: {row}");
            row["preset"]
                .as_str()
                .unwrap_or_else(|| panic!("{prop}: preset missing: {row}"))
                .to_owned()
        })
        .collect();
    presets.sort();
    assert_eq!(
        presets,
        owned_gpus(&["rtx4090", "rtx5090"]),
        "{prop}: status preset split"
    );

    let out_dir = sb.work_dir.join("frames");
    let out_s = path_str(&out_dir);
    let render = sb.ba_session(
        "film",
        &[
            "render.sequence",
            "--provider",
            "lab",
            "--preset",
            "rtx5090,rtx4090",
            "--count",
            "2",
            "--cloud-only",
            "--keep-warm",
            "300s",
            "--width",
            "64",
            "--height",
            "36",
            "--frame_start",
            "1",
            "--frame_end",
            "6",
            "--samples",
            "1",
            "--out_dir",
            &out_s,
        ],
    )?;
    assert_redacted(&render, prop);
    let render_json = ok_json(&render, prop);
    assert_eq!(
        render_json["frames_rendered"], 6,
        "{prop}: render JSON: {render_json}"
    );
    for frame in 1u32..=6 {
        assert_png(&out_dir.join(format!("frame_{frame:04}.png")), 64, 36, prop);
    }
    assert_eq!(
        mock.quoted_gpus().len(),
        3,
        "{prop}: warm reuse must not issue new quotes"
    );
    assert_eq!(
        mock.attempted_gpus().len(),
        3,
        "{prop}: warm reuse must not issue new creates"
    );
    assert_eq!(
        mock.counts().creates,
        2,
        "{prop}: no extra creates on reuse"
    );
    assert_eq!(
        mock.counts().deletes,
        0,
        "{prop}: pods still warm after reuse"
    );
    assert_eq!(mock.active_owned_pods(), 2, "{prop}: both pods still warm");
    assert_eq!(
        mock.live_worker_pods(),
        2,
        "{prop}: both workers still live"
    );

    let down = farm_down(&sb, "film", "lab");
    assert_redacted(&down, prop);
    let down_json = ok_json(&down, prop);
    assert_eq!(down_json["instances"], json!([]), "{prop}: down instances");
    assert!(
        down_json["spent_micro"].as_u64().is_some_and(|s| s > 0),
        "{prop}: down spend: {down_json}"
    );
    assert_eq!(mock.counts().deletes, 2, "{prop}: deletes after down");
    assert_eq!(mock.active_owned_pods(), 0, "{prop}: pods after down");
    assert_eq!(mock.live_worker_pods(), 0, "{prop}: workers after down");
    assert!(
        mock.all_recorded_pids_dead(),
        "{prop}: worker PID still alive"
    );
    assert!(no_use_locks(&sb), "{prop}: orphan .use lock after down");
    mock.assert_clean(prop);
    sb.shutdown_session("film");
    Ok(())
}

fn check_shadeform_fallback(bins: &Bins, prop: &str) -> Result<()> {
    let mock = CloudMock::new(Api::Shadeform, bins.clone())?;
    let sb = new_cloud_home("t25d-01-sf", bins, &mock)?;
    let installed = install_lab(&sb, Api::Shadeform, &[], prop);
    assert_eq!(installed["installed"], "lab", "{prop}: shadeform add");
    mock.set_quote_mode("RTX4090", QuoteMode::Unavailable);

    let up = farm_up(&sb, "film", "lab", "rtx4090,l40s", 1, "60s", &[]);
    assert_redacted(&up, prop);
    let up_json = ok_json(&up, prop);
    assert_eq!(up_json["created"], 1, "{prop}: shadeform {up_json}");
    assert_eq!(
        up_json["presets"],
        json!(["l40s"]),
        "{prop}: shadeform presets {up_json}"
    );
    assert!(
        up.stderr
            .contains("preset_fallback provider=lab from=rtx4090 to=l40s"),
        "{prop}: shadeform fallback warning: {}",
        up.stderr
    );
    assert!(
        up.stderr.contains("reason=no matching provider offer"),
        "{prop}: shadeform quote-miss reason: {}",
        up.stderr
    );
    assert_eq!(
        mock.quoted_gpus(),
        owned_gpus(&["RTX4090", "L40S"]),
        "{prop}: shadeform quote order"
    );
    assert_eq!(
        mock.attempted_gpus(),
        owned_gpus(&["L40S"]),
        "{prop}: shadeform create SKU"
    );
    let records = mock.create_records();
    assert_eq!(records.len(), 1, "{prop}: shadeform create records");
    let rec = &records[0];
    assert_eq!(rec.gpu, "L40S", "{prop}: shadeform created SKU");
    assert!(rec.id.is_some(), "{prop}: shadeform create id");
    let expected = json!({
        "name": rec.tag,
        "cloud": "massedcompute",
        "region": "desmoines-usa-1",
        "shade_instance_type": "L40S",
        "shade_cloud": true,
        "rental_type": "on_demand",
        "auto_delete": {"spend_threshold": "2.583334"},
        "launch_configuration": {
            "type": "docker",
            "docker_configuration": {
                "image": IMAGE,
                "shared_memory_in_gb": 8,
                "envs": [{"name": "BAKU_JOIN_TOKEN", "value": rec.token}]
            }
        }
    });
    assert_eq!(rec.body, expected, "{prop}: shadeform create body");
    let status = farm_status(&sb, "film", "lab", prop);
    assert_eq!(
        status["instances"][0]["preset"], "l40s",
        "{prop}: shadeform status: {status}"
    );
    let down = farm_down(&sb, "film", "lab");
    assert_redacted(&down, prop);
    let down_json = ok_json(&down, prop);
    assert_eq!(down_json["instances"], json!([]), "{prop}: shadeform down");
    assert_eq!(mock.counts().creates, 1, "{prop}: shadeform creates");
    assert_eq!(mock.counts().deletes, 1, "{prop}: shadeform deletes");
    assert_eq!(mock.active_owned_pods(), 0, "{prop}: shadeform pods");
    assert!(mock.all_recorded_pids_dead(), "{prop}: shadeform PID alive");
    mock.assert_clean(prop);
    sb.shutdown_session("film");
    Ok(())
}

fn check_huggingface_fallback(bins: &Bins, prop: &str) -> Result<()> {
    let mock = CloudMock::new(Api::Huggingface, bins.clone())?;
    let sb = new_cloud_home("t25d-01-hf", bins, &mock)?;
    let installed = install_lab(&sb, Api::Huggingface, &[], prop);
    assert_eq!(installed["installed"], "lab", "{prop}: huggingface add");
    mock.set_quote_mode("all", QuoteMode::Unavailable);

    let up = farm_up(&sb, "film", "lab", "l40s,a100", 1, "60s", &[]);
    assert_redacted(&up, prop);
    let up_json = ok_json(&up, prop);
    assert_eq!(up_json["created"], 1, "{prop}: huggingface {up_json}");
    assert_eq!(
        up_json["presets"],
        json!(["a100"]),
        "{prop}: huggingface presets {up_json}"
    );
    assert!(
        up.stderr
            .contains("preset_fallback provider=lab from=l40s to=a100"),
        "{prop}: huggingface fallback warning: {}",
        up.stderr
    );
    assert!(
        up.stderr.contains("reason=no matching provider offer"),
        "{prop}: huggingface quote-miss reason: {}",
        up.stderr
    );
    assert_eq!(
        mock.quoted_gpus(),
        owned_gpus(&["all", "all"]),
        "{prop}: huggingface hardware quotes"
    );
    assert_eq!(
        mock.attempted_gpus(),
        owned_gpus(&["a100-large"]),
        "{prop}: huggingface create SKU"
    );
    let records = mock.create_records();
    assert_eq!(records.len(), 1, "{prop}: huggingface create records");
    let rec = &records[0];
    assert_eq!(rec.gpu, "a100-large", "{prop}: huggingface created SKU");
    assert!(rec.id.is_some(), "{prop}: huggingface create id");
    let expected = json!({
        "dockerImage": IMAGE,
        "flavor": "a100-large",
        "secrets": {"BAKU_JOIN_TOKEN": rec.token},
        "labels": {"baku": rec.tag},
        "attempts": 1
    });
    assert_eq!(rec.body, expected, "{prop}: huggingface create body");
    let status = farm_status(&sb, "film", "lab", prop);
    assert_eq!(
        status["instances"][0]["preset"], "a100",
        "{prop}: huggingface status: {status}"
    );
    let down = farm_down(&sb, "film", "lab");
    assert_redacted(&down, prop);
    let down_json = ok_json(&down, prop);
    assert_eq!(
        down_json["instances"],
        json!([]),
        "{prop}: huggingface down"
    );
    assert_eq!(mock.counts().creates, 1, "{prop}: huggingface creates");
    assert_eq!(mock.counts().deletes, 1, "{prop}: huggingface deletes");
    assert_eq!(mock.active_owned_pods(), 0, "{prop}: huggingface pods");
    assert!(
        mock.all_recorded_pids_dead(),
        "{prop}: huggingface PID alive"
    );
    mock.assert_clean(prop);
    sb.shutdown_session("film");
    Ok(())
}

fn check_custom_fallback(bins: &Bins, prop: &str) -> Result<()> {
    let mock = CloudMock::new(Api::Custom, bins.clone())?;
    let sb = new_cloud_home("t25d-01-custom", bins, &mock)?;
    let installed = install_lab(&sb, Api::Custom, &[], prop);
    assert_eq!(installed["installed"], "lab", "{prop}: custom add");
    mock.stockout_gpu("render", 400, "out of stock capacity");

    let up = farm_up(&sb, "film", "lab", "render,render2", 1, "60s", &[]);
    assert_redacted(&up, prop);
    let up_json = ok_json(&up, prop);
    assert_eq!(up_json["created"], 1, "{prop}: custom {up_json}");
    assert_eq!(
        up_json["presets"],
        json!(["render2"]),
        "{prop}: custom presets {up_json}"
    );
    assert!(
        up.stderr
            .contains("preset_fallback provider=lab from=render to=render2"),
        "{prop}: custom fallback warning: {}",
        up.stderr
    );
    assert!(
        up.stderr
            .contains("provider refused create (HTTP 400): out of stock capacity"),
        "{prop}: custom stockout reason: {}",
        up.stderr
    );
    assert_eq!(
        mock.quoted_gpus(),
        owned_gpus(&["render", "render2"]),
        "{prop}: custom quote order"
    );
    assert_eq!(
        mock.attempted_gpus(),
        owned_gpus(&["render", "render2"]),
        "{prop}: custom create attempt order"
    );
    let records = mock.create_records();
    assert_eq!(records.len(), 2, "{prop}: custom create records");
    assert!(records[0].id.is_none(), "{prop}: custom stockout has no id");
    let rec = &records[1];
    assert_eq!(rec.gpu, "render2", "{prop}: custom created SKU");
    assert!(rec.id.is_some(), "{prop}: custom create id");
    let expected = json!({
        "tag": rec.tag,
        "sku": "render2",
        "disk_gb": 80,
        "image": IMAGE,
        "secrets": {"BAKU_JOIN_TOKEN": rec.token},
        "budget_micro_usd": 1_550_000
    });
    assert_eq!(rec.body, expected, "{prop}: custom create body");
    let status = farm_status(&sb, "film", "lab", prop);
    assert_eq!(
        status["instances"][0]["preset"], "render2",
        "{prop}: custom status: {status}"
    );
    let down = farm_down(&sb, "film", "lab");
    assert_redacted(&down, prop);
    let down_json = ok_json(&down, prop);
    assert_eq!(down_json["instances"], json!([]), "{prop}: custom down");
    assert_eq!(mock.counts().creates, 1, "{prop}: custom creates");
    assert_eq!(mock.counts().deletes, 1, "{prop}: custom deletes");
    assert_eq!(mock.active_owned_pods(), 0, "{prop}: custom pods");
    assert!(mock.all_recorded_pids_dead(), "{prop}: custom PID alive");
    mock.assert_clean(prop);
    sb.shutdown_session("film");
    Ok(())
}

/// Quote-stage fallback and exact create wire contracts across ShadeForm,
/// HuggingFace and a custom multi-preset provider, each ending at zero pods.
#[test]
#[ignore = "cloud-mock"]
fn cloud_mock_bb_25d_01_shadeform_hf_custom_fallback_wire_contracts() -> Result<()> {
    let prop = "P-BB-25D-01-T3";
    let bins = require_cloud_mock(prop);
    check_shadeform_fallback(&bins, prop)?;
    check_huggingface_fallback(&bins, prop)?;
    check_custom_fallback(&bins, prop)?;
    Ok(())
}

/// RunPod continental region catalog ranking, explicit region pinning, volume
/// mount/env wiring for both custom and default mounts, and mutual-exclusion
/// rejection for placement aliases with zero provider requests or creates.
#[test]
#[ignore = "cloud-mock"]
fn cloud_mock_bb_25d_01_region_catalog_and_volume_wiring() -> Result<()> {
    let prop = "P-BB-25D-01-T4";
    let bins = require_cloud_mock(prop);
    let mock = CloudMock::new(Api::Runpod, bins.clone())?;
    let sb = new_cloud_home("t25d-01-region", &bins, &mock)?;
    let installed = install_lab(&sb, Api::Runpod, &[], prop);
    assert_eq!(installed["installed"], "lab", "{prop}: {installed}");

    assert_rejected_before_http(
        &sb,
        &mock,
        &["--cloud-region", "EU", "--region", "EU"],
        "specify at most one of --cloud-region or --region",
        prop,
    );
    assert_rejected_before_http(
        &sb,
        &mock,
        &[
            "--cloud-volume",
            "vol-123:/mnt/shared-cas",
            "--volume-id",
            "vol-999",
        ],
        "do not combine --cloud-volume with --volume-id/--volume-mount",
        prop,
    );
    assert_eq!(
        mock.counts().requests,
        0,
        "{prop}: rejected flags hit provider"
    );
    assert!(
        mock.create_records().is_empty(),
        "{prop}: rejected flags created"
    );

    let dc_body = json!({
        "dataCenters": [
            {
                "id": "EU-CZ-1",
                "gpuAvailability": [{"id": RTX_4090, "availability": "LOW"}]
            },
            {
                "id": "EU-RO-1",
                "gpuAvailability": [{"id": RTX_4090, "availability": "HIGH"}]
            },
            {
                "id": "EU-NL-1",
                "gpuAvailability": [{"id": RTX_4090, "availability": "MEDIUM"}]
            },
            {
                "id": "EU-XX-1",
                "gpuAvailability": [{"id": L40S_SKU, "availability": "HIGH"}]
            }
        ]
    });
    mock.lock().datacenters_response = Some(HttpAction::Reply(HttpResponse::json(200, &dc_body)));

    let up = farm_up(
        &sb,
        "film",
        "lab",
        "rtx4090",
        1,
        "60s",
        &[
            "--cloud-region",
            "EU",
            "--cloud-volume",
            "vol-123:/mnt/shared-cas",
        ],
    );
    assert_redacted(&up, prop);
    let up_json = ok_json(&up, prop);
    assert_eq!(up_json["created"], 1, "{prop}: {up_json}");
    assert_eq!(up_json["presets"], json!(["rtx4090"]), "{prop}: {up_json}");
    assert_eq!(
        mock.lock().datacenter_queries.clone(),
        owned_gpus(&["/v2/catalog/datacenters?regions=EUROPE&include=GPU_AVAILABILITY"]),
        "{prop}: exact datacenter catalog query"
    );
    assert_eq!(
        mock.quoted_gpus(),
        owned_gpus(&[RTX_4090]),
        "{prop}: quote before catalog placement"
    );
    let records = mock.create_records();
    assert_eq!(records.len(), 1, "{prop}: first create record count");
    let rec = &records[0];
    assert!(rec.id.is_some(), "{prop}: first create accepted");
    let expected_body = json!({
        "name": rec.tag,
        "image": IMAGE,
        "gpu": {"id": RTX_4090, "count": 1},
        "cloud": "SECURE",
        "dataCenterIds": ["EU-RO-1", "EU-NL-1", "EU-CZ-1"],
        "disk": 50,
        "env": {
            "BAKU_JOIN_TOKEN": rec.token,
            "BAKU_SHARED_CACHE_DIR": "/mnt/shared-cas"
        },
        "mounts": {
            "network": [{"volumeId": "vol-123", "path": "/mnt/shared-cas"}]
        },
        "ports": [],
        "restarts": {"policy": "NEVER", "terminateOnExit": true}
    });
    assert_eq!(rec.body, expected_body, "{prop}: region/volume create body");
    assert_eq!(mock.active_owned_pods(), 1, "{prop}: pod after first up");
    let status = farm_status(&sb, "film", "lab", prop);
    assert_eq!(
        status["instances"][0]["preset"], "rtx4090",
        "{prop}: status after first up: {status}"
    );
    let down = farm_down(&sb, "film", "lab");
    let down_json = ok_json(&down, prop);
    assert_eq!(down_json["instances"], json!([]), "{prop}: first down");
    assert_eq!(mock.counts().deletes, 1, "{prop}: first delete");
    assert_eq!(mock.active_owned_pods(), 0, "{prop}: pods after first down");
    assert!(mock.all_recorded_pids_dead(), "{prop}: first PID alive");

    let up2 = farm_up(
        &sb,
        "film",
        "lab",
        "rtx4090",
        1,
        "60s",
        &["--cloud-region", "EU-RO-1", "--cloud-volume", "vol-456"],
    );
    assert_redacted(&up2, prop);
    let up2_json = ok_json(&up2, prop);
    assert_eq!(up2_json["created"], 1, "{prop}: second up {up2_json}");
    let records2 = mock.create_records();
    assert_eq!(records2.len(), 2, "{prop}: second create record count");
    let rec2 = &records2[1];
    assert!(rec2.id.is_some(), "{prop}: second create accepted");
    let expected_body2 = json!({
        "name": rec2.tag,
        "image": IMAGE,
        "gpu": {"id": RTX_4090, "count": 1},
        "cloud": "SECURE",
        "dataCenterIds": ["EU-RO-1"],
        "disk": 50,
        "env": {
            "BAKU_JOIN_TOKEN": rec2.token,
            "BAKU_SHARED_CACHE_DIR": "/runpod-volume"
        },
        "mounts": {
            "network": [{"volumeId": "vol-456", "path": "/runpod-volume"}]
        },
        "ports": [],
        "restarts": {"policy": "NEVER", "terminateOnExit": true}
    });
    assert_eq!(
        rec2.body, expected_body2,
        "{prop}: default volume mount create body"
    );
    assert_eq!(
        mock.lock().datacenter_queries.len(),
        1,
        "{prop}: explicit datacenter ID must not query the region catalog"
    );
    let down2 = farm_down(&sb, "film", "lab");
    assert_redacted(&down2, prop);
    let down2_json = ok_json(&down2, prop);
    assert_eq!(down2_json["instances"], json!([]), "{prop}: second down");
    assert_eq!(
        mock.counts().deletes,
        2,
        "{prop}: deletes after second down"
    );
    assert_eq!(
        mock.active_owned_pods(),
        0,
        "{prop}: pods after second down"
    );
    assert!(mock.all_recorded_pids_dead(), "{prop}: second PID alive");
    assert!(no_use_locks(&sb), "{prop}: orphan .use lock after down");
    mock.assert_clean(prop);
    sb.shutdown_session("film");
    Ok(())
}

fn staged_run_case(bins: &Bins, label: &str, partial: bool, prop: &str) -> Result<()> {
    let mock = CloudMock::new(Api::Runpod, bins.clone())?;
    let mut sb = new_cloud_home(label, bins, &mock)?;
    sb.timeout = Duration::from_secs(240);
    let installed = install_lab(&sb, Api::Runpod, &["--max-instances", "3"], prop);
    assert_eq!(installed["installed"], "lab", "{prop}: {installed}");
    if partial {
        mock.set_gpu_capacity(RTX_5090, 1, 400, "no longer any instances available");
    }
    let studio = sb.root.join("studio");
    let script = studio.join("scene.blood");
    std::fs::write(&script, ANIM_CUBE_BLOOD)?;
    let out_dir = studio.join("frames");
    let out_s = path_str(&out_dir);
    let mut run_cmd = sb.ba_cmd();
    run_cmd.current_dir(&studio).arg("run").arg(&script).args([
        "--session",
        "film",
        "--provider",
            "lab",
            "--preset",
            "rtx5090",
            "--count",
            "2",
            "--cloud-only",
            "--width",
            "64",
            "--height",
            "36",
            "--samples",
            "1",
            "--frame_start",
            "1",
            "--frame_end",
            "2",
            "--out_dir",
            &out_s,
            "--no-qa",
    ]);
    let run = ba_tear_bb::run_command(run_cmd, None, sb.timeout)?;
    assert_redacted(&run, prop);
    let run_json = ok_json(&run, prop);
    assert_eq!(run_json["schema"], "baku.run/1", "{prop}: {run_json}");
    assert_eq!(run_json["ok"], true, "{prop}: {run_json}");
    assert_eq!(run_json["remote"], true, "{prop}: {run_json}");
    assert_eq!(
        run_json["home_bake_bytes_sent"], 0,
        "{prop}: remote bake must not send raw Home bytes: {run_json}"
    );
    assert_eq!(
        run_json["sequence"]["frames_rendered"], 2,
        "{prop}: sequence JSON: {run_json}"
    );
    for frame in 1u32..=2 {
        assert_png(&out_dir.join(format!("frame_{frame:04}.png")), 64, 36, prop);
    }
    let counts = mock.counts();
    if partial {
        assert!(
            run.stderr
                .contains("warning: partial cloud scale-out for provider 'lab' (0/1)"),
            "{prop}: missing partial scale-out warning: {}",
            run.stderr
        );
        assert!(
            run.stderr
                .contains("provider refused create (HTTP 400): no longer any instances available"),
            "{prop}: missing extra-pod refusal reason: {}",
            run.stderr
        );
        assert!(
            run.stderr
                .contains("warning: cloud scale-out added 0/1 extra worker(s); continuing render on 1 ready worker(s)"),
            "{prop}: missing zero-extra continuation warning: {}",
            run.stderr
        );
        assert_eq!(counts.creates, 1, "{prop}: partial creates");
        assert_eq!(counts.deletes, 1, "{prop}: partial deletes");
        assert_eq!(
            mock.quoted_gpus(),
            owned_gpus(&[RTX_5090, RTX_5090]),
            "{prop}: partial quote count"
        );
        assert_eq!(
            mock.attempted_gpus(),
            owned_gpus(&[RTX_5090, RTX_5090, RTX_5090, RTX_5090]),
            "{prop}: partial create attempts"
        );
        let records = mock.create_records();
        assert_eq!(records.len(), 4, "{prop}: partial create records");
        assert!(records[0].id.is_some(), "{prop}: solver pod accepted");
        for rec in &records[1..] {
            assert!(rec.id.is_none(), "{prop}: extra pods must not exist");
        }
    } else {
        assert!(
            !run.stderr.contains("partial cloud scale-out"),
            "{prop}: unexpected partial warning: {}",
            run.stderr
        );
        assert!(
            !run.stderr.contains("cloud scale-out added 0/"),
            "{prop}: unexpected zero-extra warning: {}",
            run.stderr
        );
        assert_eq!(counts.creates, 2, "{prop}: full creates");
        assert_eq!(counts.deletes, 2, "{prop}: full deletes");
        assert_eq!(
            mock.quoted_gpus(),
            owned_gpus(&[RTX_5090, RTX_5090]),
            "{prop}: full quote count"
        );
        assert_eq!(
            mock.attempted_gpus(),
            owned_gpus(&[RTX_5090, RTX_5090]),
            "{prop}: full create attempts"
        );
        let records = mock.create_records();
        assert_eq!(records.len(), 2, "{prop}: full create records");
        assert!(
            records.iter().all(|rec| rec.id.is_some()),
            "{prop}: both scale-out pods accepted"
        );
    }
    assert_eq!(mock.active_owned_pods(), 0, "{prop}: pods after run");
    assert_eq!(mock.live_worker_pods(), 0, "{prop}: workers after run");
    assert!(
        mock.all_recorded_pids_dead(),
        "{prop}: worker PID still alive"
    );
    let status = farm_status(&sb, "film", "lab", prop);
    assert_eq!(status["instances"], json!([]), "{prop}: status instances");
    assert!(
        status["spent_micro"].as_u64().is_some_and(|s| s > 0),
        "{prop}: status spent: {status}"
    );
    let down = farm_down(&sb, "film", "lab");
    assert_redacted(&down, prop);
    let down_json = ok_json(&down, prop);
    assert_eq!(down_json["instances"], json!([]), "{prop}: down instances");
    assert!(no_use_locks(&sb), "{prop}: orphan .use lock after down");
    mock.assert_clean(prop);
    sb.shutdown_session("film");
    Ok(())
}

/// Staged 1-to-N `ba run --cloud-only`: a full two-worker scale-out creates and
/// retires two pods, while a partial extra-pod stockout still finishes the
/// render on the solver pod and leaves zero pods and dead worker PIDs.
#[test]
#[ignore = "cloud-mock"]
fn cloud_mock_bb_25d_01_staged_scale_out_and_in_dc_ba_run() -> Result<()> {
    let prop = "P-BB-25D-01-T5";
    let bins = require_cloud_mock(prop);
    staged_run_case(&bins, "t25d-01-scale", false, prop)?;
    staged_run_case(&bins, "t25d-01-scale-part", true, prop)?;
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outcome {
    Ok,
    QuoteUnavailable,
    Capacity503,
    Capacity429,
    Capacity400,
    Billing400,
    Auth403,
    Ambiguous500,
}

const OUTCOMES: [Outcome; 8] = [
    Outcome::Ok,
    Outcome::QuoteUnavailable,
    Outcome::Capacity503,
    Outcome::Capacity429,
    Outcome::Capacity400,
    Outcome::Billing400,
    Outcome::Auth403,
    Outcome::Ambiguous500,
];

#[derive(Clone, Copy, Debug)]
enum Terminal {
    Success(usize),
    Exhausted,
    Definitive {
        code: u16,
        detail: &'static str,
        slot: usize,
    },
    Ambiguous {
        slot: usize,
    },
}

const PBT_PRESETS: [&str; 3] = ["rtx5090", "rtx4090", "l40s"];
const PBT_GPUS: [&str; 3] = [RTX_5090, RTX_4090, L40S_SKU];
const PBT_RATES: [u64; 3] = [2_500_000, 1_200_000, 2_000_000];

/// Property over generated three-SKU outcome triples: the broker advances only
/// on quote misses and transient capacity refusals, stops on definitive
/// non-capacity refusals and unconfirmed creates without trying later SKUs, and
/// after `farm down` / `farm reconcile` always leaves zero live pods and PIDs.
#[test]
#[ignore = "cloud-mock"]
fn cloud_mock_bb_25d_01_pbt_preset_fallback_chain() {
    let prop = "P-BB-25D-01-T6";
    let bins = require_cloud_mock(prop);
    let triple = gens::tuple((
        gens::usize_range(0..=(OUTCOMES.len() - 1)),
        gens::usize_range(0..=(OUTCOMES.len() - 1)),
        gens::usize_range(0..=(OUTCOMES.len() - 1)),
    ));
    bb_property(prop, 6, triple, |_cx, (a, b, c)| {
        let kinds = [OUTCOMES[a], OUTCOMES[b], OUTCOMES[c]];
        let mock = CloudMock::new(Api::Runpod, bins.clone()).expect("cloud mock");
        let sb = new_cloud_home("t25d-01-pbt", &bins, &mock).expect("cloud sandbox");
        let installed = install_lab(&sb, Api::Runpod, &["--max-instances", "2"], prop);
        prop_assert_eq!(installed["installed"], "lab", "provider add");
        for (&gpu, &kind) in PBT_GPUS.iter().zip(kinds.iter()) {
            match kind {
                Outcome::Ok => {}
                Outcome::QuoteUnavailable => {
                    mock.set_quote_mode(gpu, QuoteMode::Unavailable);
                }
                Outcome::Capacity503 => {
                    mock.stockout_gpu(gpu, 503, "no available instances");
                }
                Outcome::Capacity429 => {
                    mock.stockout_gpu(gpu, 429, "out of stock capacity");
                }
                Outcome::Capacity400 => {
                    mock.stockout_gpu(gpu, 400, "no available machines");
                }
                Outcome::Billing400 => {
                    mock.stockout_gpu(gpu, 400, "insufficient credit balance");
                }
                Outcome::Auth403 => {
                    mock.stockout_gpu(gpu, 403, "forbidden");
                }
                Outcome::Ambiguous500 => {
                    mock.stockout_gpu(gpu, 500, "internal server error");
                }
            }
        }

        let mut exp_quotes: Vec<String> = Vec::new();
        let mut exp_attempts: Vec<String> = Vec::new();
        let mut exp_fallbacks: Vec<(usize, usize)> = Vec::new();
        let mut attempts_logged: Vec<usize> = Vec::new();
        let mut terminal = None;
        for (i, &gpu) in PBT_GPUS.iter().enumerate() {
            exp_quotes.push(gpu.to_owned());
            match kinds[i] {
                Outcome::QuoteUnavailable => {
                    attempts_logged.push(i);
                    if i + 1 < PBT_PRESETS.len() {
                        exp_fallbacks.push((i, i + 1));
                        continue;
                    }
                    terminal = Some(Terminal::Exhausted);
                    break;
                }
                Outcome::Ok => {
                    exp_attempts.push(gpu.to_owned());
                    terminal = Some(Terminal::Success(i));
                    break;
                }
                Outcome::Capacity503 | Outcome::Capacity429 | Outcome::Capacity400 => {
                    let retries = if i + 1 < PBT_PRESETS.len() { 1 } else { 3 };
                    for _ in 0..retries {
                        exp_attempts.push(gpu.to_owned());
                    }
                    attempts_logged.push(i);
                    if i + 1 < PBT_PRESETS.len() {
                        exp_fallbacks.push((i, i + 1));
                        continue;
                    }
                    terminal = Some(Terminal::Exhausted);
                    break;
                }
                Outcome::Billing400 => {
                    exp_attempts.push(gpu.to_owned());
                    attempts_logged.push(i);
                    terminal = Some(Terminal::Definitive {
                        code: 400,
                        detail: "insufficient credit balance",
                        slot: i,
                    });
                    break;
                }
                Outcome::Auth403 => {
                    exp_attempts.push(gpu.to_owned());
                    attempts_logged.push(i);
                    terminal = Some(Terminal::Definitive {
                        code: 403,
                        detail: "forbidden",
                        slot: i,
                    });
                    break;
                }
                Outcome::Ambiguous500 => {
                    exp_attempts.push(gpu.to_owned());
                    terminal = Some(Terminal::Ambiguous { slot: i });
                    break;
                }
            }
        }
        let terminal = terminal.expect("always terminal");

        let out = farm_up(&sb, "film", "lab", "rtx5090,rtx4090,l40s", 1, "60s", &[]);
        prop_assert!(
            !out.stdout.contains(KEY) && !out.stderr.contains(KEY),
            "credential leaked in CLI output"
        );
        prop_assert!(
            !out.stdout.contains("bkt1_") && !out.stderr.contains("bkt1_"),
            "join token leaked in CLI output"
        );
        prop_assert_eq!(
            mock.quoted_gpus(),
            exp_quotes,
            "quote order; kinds={kinds:?}; stderr={}",
            out.stderr
        );
        prop_assert_eq!(
            mock.attempted_gpus(),
            exp_attempts,
            "create attempt order; kinds={kinds:?}; stderr={}",
            out.stderr
        );

        let fallback_lines: Vec<&str> = out
            .stderr
            .lines()
            .filter(|line| line.starts_with("warning: preset_fallback"))
            .collect();
        prop_assert_eq!(
            fallback_lines.len(),
            exp_fallbacks.len(),
            "fallback warning count; kinds={kinds:?}; stderr={}",
            out.stderr
        );
        for (line, &(from, to)) in fallback_lines.iter().zip(exp_fallbacks.iter()) {
            let needle = format!(
                "provider=lab from={} to={}",
                PBT_PRESETS[from], PBT_PRESETS[to]
            );
            prop_assert!(
                line.contains(&needle),
                "fallback order: expected {needle:?} in {line:?}"
            );
        }

        match terminal {
            Terminal::Success(slot) => {
                let json = ok_json(&out, prop);
                prop_assert_eq!(json["created"], json!(1), "successful create");
                prop_assert_eq!(json["reused"], json!(0), "fresh create");
                prop_assert_eq!(
                    json["presets"],
                    json!([PBT_PRESETS[slot]]),
                    "winning preset"
                );
                prop_assert_eq!(mock.counts().creates, 1, "one pod created");
                prop_assert_eq!(mock.counts().deletes, 0, "pod still warm before down");
                let down = farm_down(&sb, "film", "lab");
                let down_json = ok_json(&down, prop);
                prop_assert_eq!(down_json["instances"], json!([]), "down empties ledger");
                prop_assert!(
                    down_json["spent_micro"].as_u64().is_some_and(|s| s > 0),
                    "down settles spend: {down_json}"
                );
                prop_assert_eq!(mock.counts().deletes, 1, "pod retired on down");
            }
            Terminal::Exhausted => {
                let err = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
                let msg = err
                    .pointer("/error/message")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                prop_assert!(
                    msg.contains("all requested presets exhausted for provider 'lab'"),
                    "loud exhaustion: {msg}"
                );
                for &slot in &attempts_logged {
                    prop_assert!(
                        msg.contains(PBT_PRESETS[slot]),
                        "exhaustion names {}: {msg}",
                        PBT_PRESETS[slot]
                    );
                }
                prop_assert_eq!(mock.counts().creates, 0, "no pod on exhaustion");
                let down = farm_down(&sb, "film", "lab");
                let down_json = ok_json(&down, prop);
                prop_assert_eq!(down_json["instances"], json!([]), "empty ledger");
                prop_assert_eq!(down_json["spent_micro"], json!(0), "no spend");
            }
            Terminal::Definitive { code, detail, slot } => {
                let err = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
                let msg = err
                    .pointer("/error/message")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let expected = format!("provider refused create (HTTP {code}): {detail}");
                prop_assert!(
                    msg.contains(&expected),
                    "refusal detail: expected {expected:?} in {msg:?}"
                );
                prop_assert!(
                    msg.contains(PBT_PRESETS[slot]),
                    "stopping preset {}: {msg}",
                    PBT_PRESETS[slot]
                );
                for &later in PBT_PRESETS.iter().skip(slot + 1) {
                    prop_assert!(
                        !msg.contains(later),
                        "later preset {later} must not be attempted: {msg}"
                    );
                }
                prop_assert_eq!(mock.counts().creates, 0, "no pod on definitive refusal");
                let down = farm_down(&sb, "film", "lab");
                let down_json = ok_json(&down, prop);
                prop_assert_eq!(down_json["instances"], json!([]), "empty ledger");
                prop_assert_eq!(down_json["spent_micro"], json!(0), "no spend");
            }
            Terminal::Ambiguous { slot } => {
                let err = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
                let msg = err
                    .pointer("/error/message")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                prop_assert!(
                    msg.contains("create unconfirmed; reserved for reconciliation"),
                    "ambiguous create error: {msg}"
                );
                let rec = farm_reconcile(&sb, "film", "lab");
                let rec_json = ok_json(&rec, prop);
                prop_assert_eq!(rec_json["instances"], json!([]), "reconcile clears");
                let reserved = charge_micro(PBT_RATES[slot], 3600);
                prop_assert!(
                    rec_json["spent_micro"]
                        .as_u64()
                        .is_some_and(|s| s >= reserved),
                    "ambiguous liability settled below {reserved}: {rec_json}"
                );
                let down = farm_down(&sb, "film", "lab");
                let down_json = ok_json(&down, prop);
                prop_assert_eq!(down_json["instances"], json!([]), "down after reconcile");
                prop_assert_eq!(mock.counts().creates, 0, "no pod on ambiguous create");
            }
        }

        prop_assert_eq!(mock.active_owned_pods(), 0, "pods after cleanup");
        prop_assert_eq!(mock.live_worker_pods(), 0, "workers after cleanup");
        prop_assert!(
            mock.all_recorded_pids_dead(),
            "worker PID alive after cleanup"
        );
        let status = farm_status(&sb, "film", "lab", prop);
        prop_assert_eq!(status["instances"], json!([]), "status ledger empty");
        mock.assert_clean(prop);
    })
    .check();
}
