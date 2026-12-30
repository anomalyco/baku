#![cfg(unix)]
//! T25: farm cloud provider registry, ledger, budget admission, HTTP boundary,
//! refusal/fallback, ambiguous-create reconciliation and lifecycle teardown.
//!
//! Tier A tests run against the stock release binaries with zero network calls.
//! Tier B cloud_mock_* tests are ignored by default and require a cloud-mock
//! capable binary pair (BA_TEAR_CLOUD_BIN_DIR / --cloud-bin-dir) plus the
//! loopback HTTP stand-in below; they never contact any real provider.

use ba_tear_bb::locks::process_alive;
use ba_tear_bb::mock_http::{HttpAction, HttpRequest, HttpResponse, MockHttpServer};
use ba_tear_bb::oracles::read_image;
use ba_tear_bb::{
    Bins, CmdOut, Sandbox, SandboxOpts, bb_property, require_cloud_mock, require_gpu, wait_until,
};
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tear_pbt::prelude::*;

const KEY: &str = "baku-mock-key";
const KEY_ENV: &str = "BAKU_MOCK_API_KEY";
const IMAGE: &str = "example.org/team/worker@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const GPU: &str = "NVIDIA GeForce RTX 5090";
const BUDGET: u64 = 2_583_334;
const DIGEST_IMAGE: &str = "example.org/team/worker@sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
const TAG_IMAGE: &str = "registry.example/team/worker:1.2.3";

const CUSTOM_CONFIG: &str = r#"{
  "version": 1,
  "adapter": {
    "origin": "https://gateway.example.com",
    "auth": "bearer",
    "quote": {
      "path": "/v1/rates/{gpu}",
      "gpu": "/sku",
      "vram": "/vram_gb",
      "price": "/hourly_micro_usd",
      "unit": "micro_usd_per_hour"
    },
    "create": {
      "path": "/v1/leases",
      "body": {
        "tag": "/tag",
        "image": "/image",
        "gpu": "/sku",
        "disk_gb": "/disk_gb",
        "private_env": { "map": "/secrets" },
        "expiry": { "unix": "/expires_at" },
        "budget": { "micro_usd": "/budget_micro_usd" }
      },
      "echo": { "gpu": "/sku" }
    },
    "list": { "path": "/v1/leases", "rows": "", "page": "complete" },
    "status": "/v1/leases/{id}",
    "terminate": { "method": "DELETE", "path": "/v1/leases/{id}" },
    "resource": { "id": "/id", "tag": "/tag", "state": "/status", "terminal": ["deleted"], "unhealthy": ["unhealthy", "failed"] }
  },
  "default_presets": ["render"],
  "presets": {
    "render": {
      "gpu": "render",
      "vram_gb": 96,
      "disk_gb": 80,
      "max_usd_per_hour": "2.50"
    }
  },
  "limits": {
    "max_instances": 8,
    "max_usd_per_hour": "20",
    "max_total_usd": "50",
    "idle_shutdown_s": 600,
    "max_lifetime_s": 0
  }
}"#;

const SCENE_BLOOD: &str = r#"use baku;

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

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn mkdir_private(path: &Path) -> Result<()> {
    fs::create_dir_all(path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

fn parse_micro(s: &str) -> Option<u64> {
    let (whole, fraction) = s.split_once('.').unwrap_or((s, ""));
    if whole.is_empty()
        || whole.len() > 9
        || fraction.len() > 6
        || s.ends_with('.')
        || !whole
            .bytes()
            .chain(fraction.bytes())
            .all(|c| c.is_ascii_digit())
    {
        return None;
    }
    let n = whole.parse::<u64>().ok()? * 1_000_000 + format!("{fraction:0<6}").parse::<u64>().ok()?;
    (n != 0).then_some(n)
}

fn usd_fixed(micro: u64) -> String {
    format!("{}.{:06}", micro / 1_000_000, micro % 1_000_000)
}

fn charge_micro(rate: u64, seconds: u64) -> u64 {
    let minutes = seconds.div_ceil(60) + 2;
    let debit = (u128::from(rate) * u128::from(minutes)).div_ceil(60);
    u64::try_from(debit).expect("charge fits u64")
}

fn parse_duration(s: &str) -> Option<u64> {
    let (n, scale) = match s.as_bytes().last() {
        Some(b's') => (&s[..s.len() - 1], 1u64),
        Some(b'm') => (&s[..s.len() - 1], 60),
        Some(b'h') => (&s[..s.len() - 1], 3600),
        _ => (s, 1),
    };
    n.parse::<u64>().ok().and_then(|v| v.checked_mul(scale))
}

fn label_ok(s: &str) -> bool {
    (1..=128).contains(&s.len())
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_' | b'.'))
        && !matches!(s, "." | "..")
}

fn repo_ok(repo: &str) -> bool {
    if !(1..=255).contains(&repo.len()) {
        return false;
    }
    let mut parts = repo.split('/');
    let Some(first) = parts.next() else {
        return false;
    };
    let first_ok = if let Some((host, port)) = first.split_once(':') {
        label_ok(host) && (1..=5).contains(&port.len()) && port.bytes().all(|b| b.is_ascii_digit())
    } else {
        label_ok(first)
    };
    first_ok && parts.all(label_ok)
}

fn tag_ok(tag: &str) -> bool {
    (1..=128).contains(&tag.len())
        && tag
            .as_bytes()
            .first()
            .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_')
        && tag
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

fn valid_image_oracle(s: &str) -> bool {
    let (name, has_digest) = match s.split_once('@') {
        Some((name, digest)) => {
            let Some(hash) = digest.strip_prefix("sha256:") else {
                return false;
            };
            if hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
                return false;
            }
            (name, true)
        }
        None => (s, false),
    };
    let last_slash = name.rfind('/');
    let tag_colon = name
        .rfind(':')
        .filter(|&colon| last_slash.is_none_or(|slash| colon > slash));
    match tag_colon {
        Some(colon) => repo_ok(&name[..colon]) && tag_ok(&name[colon + 1..]),
        None => has_digest && repo_ok(name),
    }
}

fn key_name_oracle(s: &str) -> bool {
    s.starts_with("BAKU_")
        && s.ends_with("_API_KEY")
        && (14..=96).contains(&s.len())
        && s.bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
}

fn ledger_checksum(provider: &str, payload: &[u8]) -> [u8; 32] {
    let hash = blake3::Hasher::new_derive_key("Baku cloud farm ledger v1")
        .update(provider.as_bytes())
        .update(&[0])
        .update(payload)
        .finalize();
    *hash.as_bytes()
}

fn ledger_path(sb: &Sandbox, provider: &str) -> PathBuf {
    sb.state_dir
        .join("farm/cloud")
        .join(format!("ledger-{provider}.bin"))
}

fn write_ledger_bytes(sb: &Sandbox, provider: &str, bytes: &[u8]) -> Result<PathBuf> {
    let dir = sb.state_dir.join("farm/cloud");
    mkdir_private(&sb.state_dir.join("farm"))?;
    mkdir_private(&dir)?;
    let path = ledger_path(sb, provider);
    if path.is_symlink() {
        fs::remove_file(&path)?;
    }
    fs::write(&path, bytes)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600))?;
    }
    Ok(path)
}

fn write_ledger(sb: &Sandbox, provider: &str, ledger: &Value) -> Result<()> {
    let payload = serde_json::to_vec(ledger)?;
    let mut bytes = payload.clone();
    bytes.extend_from_slice(&ledger_checksum(provider, &payload));
    write_ledger_bytes(sb, provider, &bytes)?;
    Ok(())
}

fn read_ledger(sb: &Sandbox, provider: &str) -> Result<Value> {
    let data = fs::read(ledger_path(sb, provider))?;
    ensure!(data.len() > 32, "ledger too short");
    let (payload, stored) = data.split_at(data.len() - 32);
    ensure!(
        ledger_checksum(provider, payload) == stored,
        "ledger checksum mismatch"
    );
    Ok(serde_json::from_slice(payload)?)
}

fn ledger_provider_id(sb: &Sandbox, provider: &str) -> Result<String> {
    let ledger = read_ledger(sb, provider)?;
    let id = ledger["provider_id"].as_str().context("missing provider_id")?;
    Ok(id.to_owned())
}

fn instance_row(
    provider_id: &str,
    suffix: &str,
    invite: &str,
    id: &str,
    session: &str,
    preset: &str,
    now: u64,
) -> Value {
    let rate_micro = 2_500_000u64;
    let keep_warm_s = 600u64;
    let reserved = charge_micro(rate_micro, keep_warm_s.max(1));
    json!({
        "tag": format!("ba-{provider_id}-{suffix}"),
        "invite": invite,
        "id": id,
        "observed_live": true,
        "recovered": false,
        "preset": preset,
        "session": session,
        "rate_micro": rate_micro,
        "started_at": now.saturating_sub(100),
        "last_active": now.saturating_sub(50),
        "keep_warm_s": keep_warm_s,
        "keep_warm_until": now + keep_warm_s,
        "expires_at": 0,
        "retiring": false,
        "reserved_micro": reserved,
    })
}

fn write_provider_wrapper(sb: &Sandbox, name: &str, config: &Value) -> Result<PathBuf> {
    let base = sb.config_home.join("baku");
    let farm = base.join("farm");
    let providers = farm.join("providers");
    mkdir_private(&base)?;
    mkdir_private(&farm)?;
    mkdir_private(&providers)?;
    let path = providers.join(format!("{name}.json"));
    let wrapper = json!({"config": config, "project": "isolated"});
    fs::write(&path, serde_json::to_vec_pretty(&wrapper)?)?;
    Ok(path)
}

fn err_envelope(out: &CmdOut, prop: &str) -> Value {
    out.assert_err(prop);
    out.assert_no_legacy_error_codes(prop);
    let value = out
        .err_json()
        .unwrap_or_else(|e| panic!("{prop}: missing JSON error envelope: {e}"));
    assert_eq!(value["ok"], false, "{prop}: ok must be false");
    let code = value["error"]["code"].as_str().expect("error.code");
    assert!(!code.is_empty(), "{prop}: empty error code");
    let message = value["error"]["message"].as_str().unwrap_or("");
    assert!(!message.is_empty(), "{prop}: empty error message");
    value
}

fn parse_ok(out: &CmdOut, prop: &str) -> Value {
    out.assert_ok(prop);
    out.assert_no_legacy_error_codes(prop);
    out.result()
        .unwrap_or_else(|e| panic!("{prop}: expected JSON on stdout: {e}"))
}

fn assert_redacted(out: &CmdOut, prop: &str) {
    for text in [&out.stdout, &out.stderr] {
        assert!(!text.contains(KEY), "{prop}: credential leaked in output");
        assert!(
            !text.contains("bkt1_"),
            "{prop}: bootstrap token leaked in output"
        );
    }
}

fn farm_up_args<'a>(
    preset: &'a str,
    count_s: &'a str,
    keep: &'a str,
    extra: &[&'a str],
) -> Vec<&'a str> {
    let mut args = vec![
        "--session",
        "film",
        "farm",
        "up",
        "--provider",
        "lab",
        "--preset",
        preset,
        "--count",
        count_s,
        "--keep-warm",
        keep,
    ];
    args.extend_from_slice(extra);
    args
}

fn install_lab(sb: &Sandbox, api: Api, extra: &[&str], prop: &str) -> Value {
    let custom_path = sb
        .write_file("custom-provider.json", CUSTOM_CONFIG)
        .expect("write custom provider file");
    let custom_str = custom_path.to_string_lossy().into_owned();
    let mut args = vec![
        "--session",
        "film",
        "farm",
        "provider",
        "add",
        "lab",
        "--api-key-env",
        KEY_ENV,
        "--image",
        IMAGE,
        "--funding-project",
        "isolated",
        "--namespace",
        "isolated",
    ];
    if api == Api::Custom {
        args.extend(["--file", custom_str.as_str(), "--origin", "https://gateway.example.com"]);
    } else {
        args.extend(["--builtin", api.name()]);
    }
    args.extend_from_slice(extra);
    let out = sb.ba(&args).expect("run provider add");
    parse_ok(&out, prop)
}

fn farm_status(sb: &Sandbox, prop: &str) -> Value {
    let out = sb
        .ba(&["--session", "film", "farm", "status", "--provider", "lab"])
        .expect("status");
    parse_ok(&out, prop)
}

fn farm_down(sb: &Sandbox) -> CmdOut {
    sb.ba(&["--session", "film", "farm", "down", "--provider", "lab"])
        .expect("down")
}

fn farm_reconcile(sb: &Sandbox) -> CmdOut {
    sb.ba(&[
        "--session",
        "film",
        "farm",
        "reconcile",
        "--provider",
        "lab",
    ])
    .expect("reconcile")
}

fn use_lock_files(sb: &Sandbox) -> Vec<String> {
    let dir = sb.state_dir.join("farm/cloud");
    let mut files: Vec<String> = fs::read_dir(dir)
        .map(|entries| {
            entries
                .flatten()
                .filter_map(|e| {
                    let name = e.file_name().to_string_lossy().into_owned();
                    name.ends_with(".use").then_some(name)
                })
                .collect()
        })
        .unwrap_or_default();
    files.sort();
    files
}

fn no_use_locks(sb: &Sandbox) -> bool {
    use_lock_files(sb).is_empty()
}

// ---------------------------------------------------------------------------
// Tier A — stock release provider registry / validation / ledger / dry-run
// ---------------------------------------------------------------------------

/// P-BB-25-1: provider add/list/show/preset/set-image/rm round-trip, exact
/// wrapper JSON on disk, legacy fields dropped, no `.binding` files.
#[test]
fn p_bb_25_1_provider_registry_crud_roundtrip() -> Result<()> {
    let prop = "P-BB-25-1";
    let sb = Sandbox::new("t25-crud")?;
    let list = sb.ba(&["--session", "film", "farm", "provider", "list"])?;
    let list = parse_ok(&list, prop);
    assert_eq!(list["builtins"], json!(["runpod", "shadeform", "huggingface"]));
    assert_eq!(list["installed"], json!([]));

    let out = sb.ba(&[
        "--session",
        "film",
        "farm",
        "provider",
        "add",
        "lab",
        "--builtin",
        "runpod",
        "--api-key-env",
        "BAKU_LAB_API_KEY",
        "--image",
        TAG_IMAGE,
        "--funding-project",
        "proj_a",
        "--funding-cap-usd",
        "10",
        "--max-instances",
        "2",
        "--max-usd-per-hour",
        "5",
        "--max-total-usd",
        "20",
        "--idle-shutdown-s",
        "30",
        "--max-lifetime-s",
        "60",
        "--namespace",
        "team",
    ])?;
    assert_eq!(parse_ok(&out, prop), json!({"installed": "lab"}));

    let provider_file = sb.config_home.join("baku/farm/providers/lab.json");
    let raw = fs::read_to_string(&provider_file)?;
    let wrapper: Value = serde_json::from_str(&raw)?;
    assert_eq!(wrapper["config"]["image"], TAG_IMAGE, "{prop}");
    assert_eq!(wrapper["config"]["api_key_env"], "BAKU_LAB_API_KEY", "{prop}");
    assert_eq!(wrapper["project"], "proj_a", "{prop}");
    let bindings = fs::read_dir(provider_file.parent().unwrap())?
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().ends_with(".binding"))
        .count();
    assert_eq!(bindings, 0, "{prop}: no .binding files may be created");
    let ledger = read_ledger(&sb, "lab")?;
    assert_eq!(ledger["spent_micro"], 0, "{prop}");
    assert_eq!(ledger["instances"], json!([]), "{prop}");
    assert_eq!(ledger_provider_id(&sb, "lab")?.len(), 12, "{prop}");

    let show = parse_ok(
        &sb.ba(&["--session", "film", "farm", "provider", "show", "lab"])?,
        prop,
    );
    assert_eq!(show["provider"], "lab", "{prop}");
    assert_eq!(show["origin"], "https://api.runpod.io", "{prop}");
    assert_eq!(show["image"], TAG_IMAGE, "{prop}");
    assert_eq!(show["namespace"], "team", "{prop}");
    assert_eq!(show["funding_project"], "proj_a", "{prop}");
    assert_eq!(show["funding_cap_usd"], "10", "{prop}");
    assert_eq!(show["limits"]["max_instances"], 2, "{prop}");
    assert_eq!(show["limits"]["max_usd_per_hour"], "5", "{prop}");
    assert_eq!(show["limits"]["max_total_usd"], "20", "{prop}");
    assert_eq!(show["limits"]["idle_shutdown_s"], 30, "{prop}");
    assert_eq!(show["limits"]["max_lifetime_s"], 60, "{prop}");
    assert_eq!(
        show["default_presets"],
        json!(["rtx5090", "rtx4090", "l40s"]),
        "{prop}"
    );
    assert_eq!(show["presets"]["rtx5090"]["gpu"], GPU, "{prop}");
    assert_eq!(show["presets"]["rtx5090"]["vram_gb"], 32, "{prop}");

    let set = sb.ba(&[
        "--session",
        "film",
        "farm",
        "provider",
        "set-image",
        "lab",
        DIGEST_IMAGE,
    ])?;
    assert_eq!(
        parse_ok(&set, prop),
        json!({"provider": "lab", "image": DIGEST_IMAGE})
    );
    let bad_set = sb.ba(&[
        "--session",
        "film",
        "farm",
        "provider",
        "set-image",
        "lab",
        "latest",
    ])?;
    let err = err_envelope(&bad_set, prop);
    assert_eq!(err["error"]["code"], "VALIDATION_ERROR", "{prop}");
    let show = parse_ok(
        &sb.ba(&["--session", "film", "farm", "provider", "show", "lab"])?,
        prop,
    );
    assert_eq!(show["image"], DIGEST_IMAGE, "{prop}");

    // Legacy top-level binding fields are ignored on load and dropped on write.
    let mut legacy: Value = serde_json::from_str(&fs::read_to_string(&provider_file)?)?;
    legacy["digest"] = json!("d".repeat(64));
    legacy["roots"] = json!("b".repeat(64));
    legacy["ledger_id"] = json!("18753a5f3e1d");
    legacy["fingerprint"] = json!("0".repeat(64));
    fs::write(&provider_file, serde_json::to_vec_pretty(&legacy)?)?;
    fs::write(
        provider_file.parent().unwrap().join("credential-deadbeef.binding"),
        b"stale",
    )?;
    let set2 = sb.ba(&[
        "--session",
        "film",
        "farm",
        "provider",
        "set-image",
        "lab",
        TAG_IMAGE,
    ])?;
    assert_eq!(
        parse_ok(&set2, prop),
        json!({"provider": "lab", "image": TAG_IMAGE})
    );
    let saved: Value = serde_json::from_slice(&fs::read(&provider_file)?)?;
    assert_eq!(saved["config"]["image"], TAG_IMAGE, "{prop}");
    for removed in ["digest", "roots", "ledger_id", "fingerprint"] {
        assert!(
            saved.get(removed).is_none(),
            "{prop}: legacy field {removed} survived rewrite"
        );
    }

    // Add a custom preset from a JSON file, then move it to EU placement.
    let preset_file = sb.write_file(
        "preset.json",
        r#"{"gpu":"NVIDIA A100","vram_gb":80,"disk_gb":50,"cloud":"SECURE","max_usd_per_hour":"2.5"}"#,
    )?;
    let preset_path = preset_file.to_string_lossy().into_owned();
    let preset_out = sb.ba(&[
        "--session",
        "film",
        "farm",
        "provider",
        "preset",
        "lab",
        "custom",
        &preset_path,
    ])?;
    assert_eq!(
        parse_ok(&preset_out, prop),
        json!({"provider": "lab", "preset": "custom"})
    );
    let region_out = sb.ba(&[
        "--session",
        "film",
        "farm",
        "provider",
        "preset",
        "lab",
        "custom",
        "--cloud-region",
        "EU-RO-1",
    ])?;
    assert_eq!(
        parse_ok(&region_out, prop),
        json!({"provider": "lab", "preset": "custom"})
    );
    let show = parse_ok(
        &sb.ba(&["--session", "film", "farm", "provider", "show", "lab"])?,
        prop,
    );
    assert_eq!(show["presets"]["custom"]["gpu"], "NVIDIA A100", "{prop}");
    assert_eq!(show["presets"]["custom"]["vram_gb"], 80, "{prop}");
    assert_eq!(show["presets"]["custom"]["region"], "EU-RO-1", "{prop}");

    let rm = sb.ba(&["--session", "film", "farm", "provider", "rm", "lab"])?;
    assert_eq!(parse_ok(&rm, prop), json!({"removed": "lab"}));
    assert!(!provider_file.exists(), "{prop}: provider file left after rm");
    let rm_again = sb.ba(&["--session", "film", "farm", "provider", "rm", "lab"])?;
    let err = err_envelope(&rm_again, prop);
    assert_eq!(err["error"]["code"], "VALIDATION_ERROR", "{prop}");
    Ok(())
}

/// P-BB-25-1 / P-BB-25-6: origin validation rejects SSRF, IP literals, userinfo,
/// non-443 ports, paths, reserved TLDs and origin mismatches with zero installs.
#[test]
fn p_bb_25_1_origin_ssrf_and_reserved_tld_rejection() -> Result<()> {
    let prop = "P-BB-25-1";
    let sb = Sandbox::new("t25-origins")?;
    let base: Value = serde_json::from_str(CUSTOM_CONFIG)?;
    let bad_origins = [
        "http://127.0.0.1",
        "http://api.example.com",
        "https://localhost",
        "https://x.local",
        "https://api.example.com:8443",
        "https://api.example.com:80",
        "https://user:pass@api.example.com",
        "https://@api.example.com",
        "https://192.168.1.10",
        "https://127.0.0.1",
        "https://[::1]",
        "https://foo.invalid",
        "https://foo.test",
        "https://foo.onion",
        "https://metadata.google.internal",
        "https://home.arpa",
        "https://api.example.com/path",
        "https://api.example.com?q=1",
        "https://api.example.com.",
        "https://a..com",
        "https://-a.com",
    ];
    for (idx, origin) in bad_origins.iter().enumerate() {
        let mut config = base.clone();
        config["adapter"]["origin"] = json!(*origin);
        let file = sb.write_file(format!("bad-{idx}.json"), serde_json::to_vec(&config)?)?;
        let file_str = file.to_string_lossy().into_owned();
        let out = sb.ba(&[
            "--session",
            "film",
            "farm",
            "provider",
            "add",
            "bad",
            "--file",
            &file_str,
            "--origin",
            *origin,
            "--api-key-env",
            KEY_ENV,
            "--image",
            IMAGE,
        ])?;
        let err = err_envelope(&out, prop);
        assert_eq!(err["error"]["code"], "VALIDATION_ERROR", "{prop}: {origin}");
        out.assert_exit(prop, 2);
    }
    // Origin must match the approved origin in the supplied file.
    let file = sb.write_file("mismatch.json", CUSTOM_CONFIG)?;
    let file_str = file.to_string_lossy().into_owned();
    let out = sb.ba(&[
        "--session",
        "film",
        "farm",
        "provider",
        "add",
        "bad",
        "--file",
        &file_str,
        "--origin",
        "https://api.runpod.io",
        "--api-key-env",
        KEY_ENV,
        "--image",
        IMAGE,
    ])?;
    let err = err_envelope(&out, prop);
    assert!(
        err["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("does not match the approved origin")),
        "{prop}: expected origin mismatch refusal, got {err}"
    );
    let list = parse_ok(
        &sb.ba(&["--session", "film", "farm", "provider", "list"])?,
        prop,
    );
    assert_eq!(
        list["installed"],
        json!([]),
        "{prop}: rejected origin installed"
    );
    Ok(())
}

/// P-BB-25-1: invalid names, images, limits, credentials, duplicate flags and
/// credential-in-metadata are rejected with exit 2 and no disk mutation.
#[test]
fn p_bb_25_1_provider_add_validation_and_credential_guard() -> Result<()> {
    let prop = "P-BB-25-1";
    let sb = Sandbox::new("t25-validate")?;
    let bad_cases: Vec<(&str, Vec<&str>)> = vec![
        (
        "bad name",
        vec!["add", "Bad", "--builtin", "runpod", "--api-key-env", "BAKU_LAB_API_KEY", "--image", TAG_IMAGE],
        ),
        (
        "unknown builtin",
        vec!["add", "lab", "--builtin", "nope", "--api-key-env", "BAKU_LAB_API_KEY", "--image", TAG_IMAGE],
        ),
        (
        "missing key env",
        vec!["add", "lab", "--builtin", "runpod", "--image", TAG_IMAGE],
        ),
        (
        "short key env",
        vec!["add", "lab", "--builtin", "runpod", "--api-key-env", "BAKU_API_KEY", "--image", TAG_IMAGE],
        ),
        (
        "lower key env",
        vec!["add", "lab", "--builtin", "runpod", "--api-key-env", "BAKU_lower_API_KEY", "--image", TAG_IMAGE],
        ),
        (
        "bad image bare",
        vec!["add", "lab", "--builtin", "runpod", "--api-key-env", "BAKU_LAB_API_KEY", "--image", "worker"],
        ),
        (
        "bad image no tag",
        vec!["add", "lab", "--builtin", "runpod", "--api-key-env", "BAKU_LAB_API_KEY", "--image", "repo/img"],
        ),
        (
        "bad image digest",
        vec!["add", "lab", "--builtin", "runpod", "--api-key-env", "BAKU_LAB_API_KEY", "--image", "repo/img@sha256:1234"],
        ),
        (
        "bad image traversal",
        vec!["add", "lab", "--builtin", "runpod", "--api-key-env", "BAKU_LAB_API_KEY", "--image", "repo/../img:v1"],
        ),
        (
        "max instances 0",
        vec!["add", "lab", "--builtin", "runpod", "--api-key-env", "BAKU_LAB_API_KEY", "--image", TAG_IMAGE, "--max-instances", "0"],
        ),
        (
        "max instances 33",
        vec!["add", "lab", "--builtin", "runpod", "--api-key-env", "BAKU_LAB_API_KEY", "--image", TAG_IMAGE, "--max-instances", "33"],
        ),
        (
        "idle 0",
        vec!["add", "lab", "--builtin", "runpod", "--api-key-env", "BAKU_LAB_API_KEY", "--image", TAG_IMAGE, "--idle-shutdown-s", "0"],
        ),
        (
        "lifetime 5",
        vec!["add", "lab", "--builtin", "runpod", "--api-key-env", "BAKU_LAB_API_KEY", "--image", TAG_IMAGE, "--max-lifetime-s", "5"],
        ),
        (
        "idle above lifetime",
        vec!["add", "lab", "--builtin", "runpod", "--api-key-env", "BAKU_LAB_API_KEY", "--image", TAG_IMAGE, "--max-lifetime-s", "10", "--idle-shutdown-s", "11"],
        ),
        (
        "usd zero",
        vec!["add", "lab", "--builtin", "runpod", "--api-key-env", "BAKU_LAB_API_KEY", "--image", TAG_IMAGE, "--max-usd-per-hour", "0"],
        ),
        (
        "usd tiny",
        vec!["add", "lab", "--builtin", "runpod", "--api-key-env", "BAKU_LAB_API_KEY", "--image", TAG_IMAGE, "--max-usd-per-hour", "0.0000001"],
        ),
        (
        "usd trailing dot",
        vec!["add", "lab", "--builtin", "runpod", "--api-key-env", "BAKU_LAB_API_KEY", "--image", TAG_IMAGE, "--max-usd-per-hour", "1."],
        ),
        (
        "usd exponent",
        vec!["add", "lab", "--builtin", "runpod", "--api-key-env", "BAKU_LAB_API_KEY", "--image", TAG_IMAGE, "--max-usd-per-hour", "1e3"],
        ),
        (
        "usd negative",
        vec!["add", "lab", "--builtin", "runpod", "--api-key-env", "BAKU_LAB_API_KEY", "--image", TAG_IMAGE, "--max-usd-per-hour", "-1"],
        ),
        (
        "usd >9 whole",
        vec!["add", "lab", "--builtin", "runpod", "--api-key-env", "BAKU_LAB_API_KEY", "--image", TAG_IMAGE, "--max-usd-per-hour", "1234567890"],
        ),
        (
        "usd >6 frac",
        vec!["add", "lab", "--builtin", "runpod", "--api-key-env", "BAKU_LAB_API_KEY", "--image", TAG_IMAGE, "--max-usd-per-hour", "1.2345678"],
        ),
        (
        "funding cap > total",
        vec!["add", "lab", "--builtin", "runpod", "--api-key-env", "BAKU_LAB_API_KEY", "--image", TAG_IMAGE, "--max-total-usd", "50", "--funding-cap-usd", "60"],
        ),
        (
        "invalid project",
        vec!["add", "lab", "--builtin", "runpod", "--api-key-env", "BAKU_LAB_API_KEY", "--image", TAG_IMAGE, "--funding-project", "bad project"],
        ),
        (
        "duplicate flag",
        vec!["add", "lab", "--builtin", "runpod", "--api-key-env", "BAKU_LAB_API_KEY", "--image", TAG_IMAGE, "--max-instances", "2", "--max-instances", "3"],
        ),
        (
        "boolean value",
        vec!["add", "lab", "--builtin", "runpod", "--api-key-env", "BAKU_LAB_API_KEY", "--image", TAG_IMAGE, "--sandbox-ready=1"],
        ),
        (
        "unknown flag",
        vec!["add", "lab", "--builtin", "runpod", "--api-key-env", "BAKU_LAB_API_KEY", "--image", TAG_IMAGE, "--bogus", "1"],
        ),
    ];
    for (label, tail) in bad_cases {
        let mut args = vec!["--session", "film", "farm", "provider"];
        args.extend_from_slice(&tail);
        let out = sb.ba(&args)?;
        let err = err_envelope(&out, prop);
        assert_eq!(err["error"]["code"], "VALIDATION_ERROR", "{prop}: {label}");
        out.assert_exit(prop, 2);
    }
    // Credential value appearing in provider metadata must be refused.
    let out = sb.ba_env(
        &[
            "--session",
            "film",
            "farm",
            "provider",
            "add",
            "lab",
            "--builtin",
            "runpod",
            "--api-key-env",
            "BAKU_TEST_API_KEY",
            "--image",
            TAG_IMAGE,
            "--funding-project",
            "supersecretvalue123",
        ],
        &[("BAKU_TEST_API_KEY", Some("supersecretvalue123"))],
    )?;
    let err = err_envelope(&out, prop);
    assert!(
        err["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("credential cannot occur in provider metadata")),
        "{prop}: expected credential metadata guard, got {err}"
    );
    // Symlinked provider file and oversized provider file are rejected.
    let real = sb.write_file("real.json", CUSTOM_CONFIG)?;
    let link = sb.path("link.json");
    std::os::unix::fs::symlink(&real, &link)?;
    let link_s = link.to_string_lossy().into_owned();
    let out = sb.ba(&[
        "--session",
        "film",
        "farm",
        "provider",
        "add",
        "bad",
        "--file",
        &link_s,
        "--origin",
        "https://gateway.example.com",
        "--api-key-env",
        KEY_ENV,
        "--image",
        IMAGE,
    ])?;
    let _ = err_envelope(&out, prop);
    let huge = sb.write_file("huge.json", vec![b' '; 129 * 1024])?;
    let huge_s = huge.to_string_lossy().into_owned();
    let out = sb.ba(&[
        "--session",
        "film",
        "farm",
        "provider",
        "add",
        "bad",
        "--file",
        &huge_s,
        "--origin",
        "https://gateway.example.com",
        "--api-key-env",
        KEY_ENV,
        "--image",
        IMAGE,
    ])?;
    let _ = err_envelope(&out, prop);
    let list = parse_ok(
        &sb.ba(&["--session", "film", "farm", "provider", "list"])?,
        prop,
    );
    assert_eq!(
        list["installed"],
        json!([]),
        "{prop}: rejected config installed"
    );
    Ok(())
}

/// P-BB-25-1: shrinkable property over image/key/limit combinations — provider
/// add acceptance matches an independent validator and accepted configs
/// round-trip through provider show.
#[test]
fn p_bb_25_1_pbt_provider_config_acceptance() {
    let images = [
        "repo/img:0.0.0-dev-119",
        "ghcr.io/anomalyco/baku-worker:latest",
        "registry.local:5000/team/worker:v1",
        DIGEST_IMAGE,
        "worker",
        "repo/img",
        "repo/img:v1;rm",
        "repo/img@sha256:1234",
    ];
    let keys = [
        "BAKU_LAB_API_KEY",
        "BAKU_RUNPOD_API_KEY",
        "BAKU_A_API_KEY",
        "BAKU_X_API_KEY",
        "RUNPOD_API_KEY",
        "BAKU_lower_API_KEY",
    ];
    let lifetimes = [0i32, 5, 10, 60];
    bb_property(
        "P-BB-25-1",
        12,
        gens::tuple((
            gens::i32_range(0..=7),
            gens::i32_range(0..=33),
            gens::i32_range(0..=80),
            gens::i32_range(0..=3),
            gens::i32_range(0..=5),
        )),
        |_cx, (image_idx, max_instances, idle, life_idx, key_idx)| {
            let image = images[image_idx as usize];
            let key = keys[key_idx as usize];
            let lifetime = lifetimes[life_idx as usize];
            let expected_ok = valid_image_oracle(image)
                && key_name_oracle(key)
                && (1..=32).contains(&max_instances)
                && idle >= 1
                && (lifetime == 0 || lifetime >= 10)
                && (lifetime == 0 || idle <= lifetime);
            let sb = Sandbox::new("pbt-add").expect("sandbox");
            let max_s = max_instances.to_string();
            let idle_s = idle.to_string();
            let life_s = lifetime.to_string();
            let out = sb
                .ba(&[
                    "--session",
                    "film",
                    "farm",
                    "provider",
                    "add",
                    "lab",
                    "--builtin",
                    "runpod",
                    "--api-key-env",
                    key,
                    "--image",
                    image,
                    "--max-instances",
                    &max_s,
                    "--idle-shutdown-s",
                    &idle_s,
                    "--max-lifetime-s",
                    &life_s,
                ])
                .expect("run provider add");
            let file = sb.config_home.join("baku/farm/providers/lab.json");
            if expected_ok {
                let v = parse_ok(&out, "P-BB-25-1");
                prop_assert_eq!(v["installed"].as_str(), Some("lab"), "P-BB-25-1");
                prop_assert!(file.is_file(), "P-BB-25-1: provider file missing");
                let show = sb
                    .ba(&["--session", "film", "farm", "provider", "show", "lab"])
                    .expect("show");
                let sv = parse_ok(&show, "P-BB-25-1");
                prop_assert_eq!(sv["image"].as_str(), Some(image), "P-BB-25-1");
                prop_assert_eq!(
                    sv["limits"]["max_instances"].as_i64(),
                    Some(i64::from(max_instances)),
                    "P-BB-25-1"
                );
                prop_assert_eq!(
                    sv["limits"]["idle_shutdown_s"].as_i64(),
                    Some(i64::from(idle)),
                    "P-BB-25-1"
                );
                prop_assert_eq!(
                    sv["limits"]["max_lifetime_s"].as_i64(),
                    Some(i64::from(lifetime)),
                    "P-BB-25-1"
                );
            } else {
                let err = err_envelope(&out, "P-BB-25-1");
                prop_assert_eq!(
                    err["error"]["code"].as_str(),
                    Some("VALIDATION_ERROR"),
                    "P-BB-25-1"
                );
                prop_assert_eq!(out.code, Some(2), "P-BB-25-1");
                prop_assert!(
                    !file.exists(),
                    "P-BB-25-1: rejected config wrote provider file"
                );
            }
        },
    )
    .check();
}

/// P-BB-25-3: independent ledger checksum oracle, read-only status projection,
/// tamper rejection without mutating bytes, group-readable/symlink/oversized
/// rejection, and active-instance removal refusal.
#[test]
fn p_bb_25_3_ledger_checksum_tamper_and_readonly_status() -> Result<()> {
    let prop = "P-BB-25-3";
    let sb = Sandbox::new("t25-ledger")?;
    let _ = install_lab(&sb, Api::Runpod, &["--max-instances", "2"], prop);
    let provider_id = ledger_provider_id(&sb, "lab")?;
    let now = unix_now();
    let row = instance_row(
        &provider_id,
        "0123456789abcdef",
        &"ab".repeat(16),
        "pod-0001",
        "film",
        "rtx5090",
        now,
    );
    let valid = json!({
        "provider_id": provider_id,
        "spent_micro": 1_234_567u64,
        "instances": [row],
        "updated_at": now,
    });
    write_ledger(&sb, "lab", &valid)?;
    let before = fs::read(ledger_path(&sb, "lab"))?;
    let status = sb.ba(&["--session", "film", "farm", "status", "--provider", "lab"])?;
    let st = parse_ok(&status, prop);
    assert_eq!(st["provider"], "lab", "{prop}");
    assert_eq!(st["spent_micro"], 1_234_567, "{prop}");
    let rows = st["instances"].as_array().unwrap();
    assert_eq!(rows.len(), 1, "{prop}");
    assert_eq!(
        rows[0]["tag"],
        format!("ba-{provider_id}-0123456789abcdef"),
        "{prop}"
    );
    assert_eq!(rows[0]["invite"], "ab".repeat(16), "{prop}");
    assert_eq!(rows[0]["preset"], "rtx5090", "{prop}");
    assert_eq!(rows[0]["session"], "film", "{prop}");
    assert_eq!(st["limits"]["max_instances"], 2, "{prop}");
    assert_eq!(
        fs::read(ledger_path(&sb, "lab"))?,
        before,
        "{prop}: status must not modify the ledger"
    );

    // Active instances refuse provider rm and leave the provider file in place.
    let provider_file = sb.config_home.join("baku/farm/providers/lab.json");
    let rm = sb.ba(&["--session", "film", "farm", "provider", "rm", "lab"])?;
    let err = err_envelope(&rm, prop);
    assert!(
        err["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("run ba farm down first")),
        "{prop}: expected active-ledger rm refusal, got {err}"
    );
    assert!(provider_file.is_file(), "{prop}: provider removed with active row");

    type LedgerMutator = Box<dyn Fn(&Sandbox) -> Result<Vec<u8>>>;
    let reject_cases: Vec<(&str, LedgerMutator)> = vec![
        (
            "flip checksum",
            Box::new(|sb| {
                let mut data = fs::read(ledger_path(sb, "lab"))?;
                let last = data.len() - 1;
                data[last] ^= 0x01;
                write_ledger_bytes(sb, "lab", &data)?;
                Ok(data)
            }),
        ),
        (
            "flip payload",
            Box::new(|sb| {
                let mut data = fs::read(ledger_path(sb, "lab"))?;
                data[5] ^= 0x20;
                write_ledger_bytes(sb, "lab", &data)?;
                Ok(data)
            }),
        ),
        (
            "truncate",
            Box::new(|sb| {
                let mut data = fs::read(ledger_path(sb, "lab"))?;
                data.pop();
                write_ledger_bytes(sb, "lab", &data)?;
                Ok(data)
            }),
        ),
        (
            "append",
            Box::new(|sb| {
                let mut data = fs::read(ledger_path(sb, "lab"))?;
                data.push(0x7b);
                write_ledger_bytes(sb, "lab", &data)?;
                Ok(data)
            }),
        ),
        (
            "invalid json",
            Box::new(|sb| {
                let payload = b"{not json}";
                let mut data = payload.to_vec();
                data.extend_from_slice(&ledger_checksum("lab", payload));
                write_ledger_bytes(sb, "lab", &data)?;
                Ok(data)
            }),
        ),
        (
            "wrong tag prefix with recomputed checksum",
            Box::new({
                let source = valid.clone();
                move |sb| {
                    let mut bad = source.clone();
                    bad["provider_id"] = json!("000000000000");
                    let payload = serde_json::to_vec(&bad)?;
                    let mut data = payload.clone();
                    data.extend_from_slice(&ledger_checksum("lab", &payload));
                    write_ledger_bytes(sb, "lab", &data)?;
                    Ok(data)
                }
            }),
        ),
        (
            "oversized",
            Box::new(|sb| {
                let data = vec![b' '; 1024 * 1024 + 1];
                write_ledger_bytes(sb, "lab", &data)?;
                Ok(data)
            }),
        ),
    ];
    for (label, build) in reject_cases {
        let data = build(&sb)?;
        let out = sb.ba(&["--session", "film", "farm", "status", "--provider", "lab"])?;
        let err = err_envelope(&out, prop);
        assert_eq!(err["error"]["code"], "VALIDATION_ERROR", "{prop}: {label}");
        out.assert_exit(prop, 2);
        assert_eq!(
            fs::read(ledger_path(&sb, "lab"))?,
            data,
            "{prop}: rejected status modified ledger ({label})"
        );
    }
    // Group-readable ledger and symlinked ledger are rejected.
    write_ledger(&sb, "lab", &valid)?;
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(ledger_path(&sb, "lab"), fs::Permissions::from_mode(0o644))?;
    }
    let out = sb.ba(&["--session", "film", "farm", "status", "--provider", "lab"])?;
    let _ = err_envelope(&out, prop);
    let symlink_target = sb.write_file("ledger-target.bin", fs::read(ledger_path(&sb, "lab"))?)?;
    fs::remove_file(ledger_path(&sb, "lab"))?;
    std::os::unix::fs::symlink(&symlink_target, ledger_path(&sb, "lab"))?;
    let out = sb.ba(&["--session", "film", "farm", "status", "--provider", "lab"])?;
    let _ = err_envelope(&out, prop);
    fs::remove_file(ledger_path(&sb, "lab"))?;

    // With an empty instance list, provider rm succeeds.
    let empty = json!({
        "provider_id": provider_id,
        "spent_micro": 1_234_567u64,
        "instances": [],
        "updated_at": now,
    });
    write_ledger(&sb, "lab", &empty)?;
    let rm = sb.ba(&["--session", "film", "farm", "provider", "rm", "lab"])?;
    assert_eq!(parse_ok(&rm, prop), json!({"removed": "lab"}));
    assert!(!provider_file.exists(), "{prop}");
    Ok(())
}

/// P-BB-25-3: shrinkable property over valid/tampered ledger bytes — status
/// accepts only checksum-clean valid ledgers and never mutates rejected bytes.
#[test]
fn p_bb_25_3_pbt_ledger_tamper_rejection() {
    let prop = "P-BB-25-3";
    let sb = Sandbox::new("pbt-ledger").expect("sandbox");
    let _ = install_lab(&sb, Api::Runpod, &["--max-instances", "2"], prop);
    let provider_id = ledger_provider_id(&sb, "lab").expect("provider id");
    bb_property(
        prop,
        12,
        gens::tuple((
            gens::u64_range(0..=5_000_000),
            gens::i32_range(0..=5),
            gens::u32_range(0..=4095),
        )),
        |_cx, (spent, tamper, pos)| {
            let now = unix_now();
            let row = instance_row(
                &provider_id,
                "0123456789abcdef",
                &"cd".repeat(16),
                "pod-0002",
                "film",
                "rtx5090",
                now,
            );
            let ledger = json!({
                "provider_id": provider_id,
                "spent_micro": spent,
                "instances": [row],
                "updated_at": now,
            });
            let payload = serde_json::to_vec(&ledger).expect("payload");
            let mut data = payload.clone();
            data.extend_from_slice(&ledger_checksum("lab", &payload));
            let mut expect_ok = true;
            match tamper {
                0 => {}
                1 => {
                    let i = (pos as usize) % payload.len();
                    data[i] ^= 0x01;
                    expect_ok = false;
                }
                2 => {
                    let i = data.len() - 1 - (pos as usize % 32);
                    data[i] ^= 0x80;
                    expect_ok = false;
                }
                3 => {
                    data.pop();
                    expect_ok = false;
                }
                4 => {
                    data.push(0x20);
                    expect_ok = false;
                }
                5 => {
                    let mut bad = ledger.clone();
                    bad["instances"][0]["tag"] =
                        json!(format!("ba-{:012x}-0123456789abcdef", 0));
                    let payload = serde_json::to_vec(&bad).expect("payload");
                    data = payload.clone();
                    data.extend_from_slice(&ledger_checksum("lab", &payload));
                    expect_ok = false;
                }
                _ => {}
            }
            write_ledger_bytes(&sb, "lab", &data).expect("write ledger");
            let out = sb
                .ba(&["--session", "film", "farm", "status", "--provider", "lab"])
                .expect("status");
            if expect_ok {
                let v = parse_ok(&out, prop);
                prop_assert_eq!(v["spent_micro"].as_u64(), Some(spent), "P-BB-25-3");
                prop_assert_eq!(
                    v["instances"].as_array().map(Vec::len),
                    Some(1),
                    "P-BB-25-3"
                );
                prop_assert_eq!(
                    fs::read(ledger_path(&sb, "lab")).expect("read"),
                    data,
                    "P-BB-25-3: status modified valid ledger"
                );
            } else {
                let err = err_envelope(&out, prop);
                prop_assert_eq!(
                    err["error"]["code"].as_str(),
                    Some("VALIDATION_ERROR"),
                    "P-BB-25-3"
                );
                prop_assert_eq!(out.code, Some(2), "P-BB-25-3");
                prop_assert_eq!(
                    fs::read(ledger_path(&sb, "lab")).expect("read"),
                    data,
                    "P-BB-25-3: rejected status modified ledger bytes"
                );
            }
        },
    )
    .check();
}

/// P-BB-25-4 / P-BB-25-2: CLI flag/error-envelope matrix for farm up and render
/// commands, including mutual-exclusion aliases and zero disk mutation.
#[test]
fn p_bb_25_2_cli_flag_error_envelope() -> Result<()> {
    let prop = "P-BB-25-2";
    let sb = Sandbox::new("t25-flags")?;
    let _ = install_lab(&sb, Api::Custom, &["--max-instances", "2"], prop);
    let provider_file = sb.config_home.join("baku/farm/providers/lab.json");
    let ledger_file = ledger_path(&sb, "lab");
    let p_before = fs::read(&provider_file)?;
    let l_before = fs::read(&ledger_file)?;
    let bad: Vec<(&str, Vec<&str>)> = vec![
        ("count zero", vec!["farm", "up", "--provider", "lab", "--preset", "render", "--count", "0", "--dry-run"]),
        ("count 33", vec!["farm", "up", "--provider", "lab", "--preset", "render", "--count", "33", "--dry-run"]),
        ("count nan", vec!["farm", "up", "--provider", "lab", "--preset", "render", "--count", "abc", "--dry-run"]),
        ("missing provider", vec!["farm", "up", "--preset", "render", "--count", "1", "--dry-run"]),
        ("missing count", vec!["farm", "up", "--provider", "lab", "--preset", "render", "--dry-run"]),
        ("usd zero", vec!["farm", "up", "--provider", "lab", "--preset", "render", "--count", "1", "--max-usd", "0", "--dry-run"]),
        ("usd tiny", vec!["farm", "up", "--provider", "lab", "--preset", "render", "--count", "1", "--max-usd", "0.0000001", "--dry-run"]),
        ("usd trailing dot", vec!["farm", "up", "--provider", "lab", "--preset", "render", "--count", "1", "--max-usd", "1.", "--dry-run"]),
        ("usd exponent", vec!["farm", "up", "--provider", "lab", "--preset", "render", "--count", "1", "--max-usd", "1e4", "--dry-run"]),
        ("usd plus", vec!["farm", "up", "--provider", "lab", "--preset", "render", "--count", "1", "--max-usd", "+1", "--dry-run"]),
        ("usd negative", vec!["farm", "up", "--provider", "lab", "--preset", "render", "--count", "1", "--max-usd", "-10", "--dry-run"]),
        ("usd fraction", vec!["farm", "up", "--provider", "lab", "--preset", "render", "--count", "1", "--max-usd", "1.1234567", "--dry-run"]),
        ("duplicate flag", vec!["farm", "up", "--provider", "lab", "--preset", "render", "--count", "1", "--count", "2", "--dry-run"]),
        ("unknown flag", vec!["farm", "up", "--provider", "lab", "--preset", "render", "--count", "1", "--bogus", "x", "--dry-run"]),
        ("boolean inline value", vec!["farm", "up", "--provider", "lab", "--preset", "render", "--count", "1", "--dry-run=1"]),
        ("bad image", vec!["farm", "up", "--provider", "lab", "--preset", "render", "--count", "1", "--image", "latest", "--dry-run"]),
        ("empty preset entry", vec!["farm", "up", "--provider", "lab", "--preset", "render,", "--count", "1", "--dry-run"]),
        ("region aliases", vec!["farm", "up", "--provider", "lab", "--preset", "render", "--count", "1", "--cloud-region", "EU", "--region", "US", "--dry-run"]),
        ("volume aliases", vec!["farm", "up", "--provider", "lab", "--preset", "render", "--count", "1", "--cloud-volume", "v:/runpod-volume", "--volume-id", "v", "--dry-run"]),
        ("keep overflow", vec!["farm", "up", "--provider", "lab", "--preset", "render", "--count", "1", "--keep-warm", "99999999999999999999h", "--dry-run"]),
        ("keep bad", vec!["farm", "up", "--provider", "lab", "--preset", "render", "--count", "1", "--keep-warm", "soon", "--dry-run"]),
    ];
    for (label, args) in bad {
        let out = sb.ba_session("film", &args)?;
        let err = err_envelope(&out, prop);
        assert_eq!(err["error"]["code"], "VALIDATION_ERROR", "{prop}: {label}");
        out.assert_exit(prop, 2);
    }
    // --chunk_size is no longer a public render parameter.
    let chunk = sb.ba_session(
        "film",
        &[
            "render.sequence",
            "--frame_start",
            "1",
            "--frame_end",
            "1",
            "--chunk_size",
            "1",
            "--out_dir",
            "/tmp/t25-chunk",
        ],
    )?;
    let _ = err_envelope(&chunk, prop);
    // --cloud-only without a provider refuses to fall back locally.
    let no_provider = sb.ba_session(
        "film",
        &["render.sequence", "--cloud-only", "--out_dir", "/tmp/t25-local"],
    )?;
    let err = err_envelope(&no_provider, prop);
    assert!(
        err["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("refusing to render locally")),
        "{prop}: expected cloud-only provider requirement, got {err}"
    );
    assert_eq!(
        fs::read(&provider_file)?,
        p_before,
        "{prop}: rejected flag mutated provider"
    );
    assert_eq!(
        fs::read(&ledger_file)?,
        l_before,
        "{prop}: rejected flag mutated ledger"
    );
    Ok(())
}

/// P-BB-25-4: dry-run reservation math and cap rejections against a seeded
/// ledger, with zero network calls, zero ledger writes and no broker startup.
#[test]
fn p_bb_25_4_dry_run_reservation_caps_and_regions() -> Result<()> {
    let prop = "P-BB-25-4";
    let sb = Sandbox::new("t25-dryrun")?;
    let mock = MockHttpServer::start(|_req| {
        HttpAction::Reply(HttpResponse::json(
            500,
            &json!({"detail": "should not be reached"}),
        ))
    })?;
    let _ = install_lab(
        &sb,
        Api::Custom,
        &[
            "--max-instances",
            "2",
            "--max-usd-per-hour",
            "5",
            "--max-total-usd",
            "10",
        ],
        prop,
    );
    let provider_id = ledger_provider_id(&sb, "lab")?;
    let now = unix_now();
    let seed = instance_row(
        &provider_id,
        "1111111111111111",
        &"12".repeat(16),
        "pod-seed",
        "other",
        "render",
        now,
    );
    let ledger = json!({
        "provider_id": provider_id,
        "spent_micro": 1_000_000u64,
        "instances": [seed],
        "updated_at": now,
    });
    write_ledger(&sb, "lab", &ledger)?;
    let before = fs::read(ledger_path(&sb, "lab"))?;
    let mock_hp = mock.host_port();
    let args = farm_up_args("render", "2", "600s", &["--dry-run"]);
    let out = sb.ba_env(
        &args,
        &[("BAKU_FARM_MOCK_HTTP", Some(mock_hp.as_str()))],
    )?;
    let err = err_envelope(&out, prop);
    assert!(
        err["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("cloud instance limit exceeded")),
        "{prop}: expected instance cap, got {err}"
    );
    assert_eq!(
        fs::read(ledger_path(&sb, "lab"))?,
        before,
        "{prop}: rejected dry-run wrote ledger"
    );
    assert_eq!(mock.request_count(), 0, "{prop}: dry-run contacted HTTP");

    // Fresh provider config for exact reservation and region checks.
    let sb2 = Sandbox::new("t25-dryrun2")?;
    let _ = install_lab(
        &sb2,
        Api::Runpod,
        &[
            "--max-instances",
            "2",
            "--max-usd-per-hour",
            "5",
            "--max-total-usd",
            "10",
        ],
        prop,
    );
    let before2 = fs::read(ledger_path(&sb2, "lab"))?;
    let dry = sb2.ba(&farm_up_args("rtx5090", "2", "600s", &["--dry-run"]))?;
    let dry_json = parse_ok(&dry, prop);
    assert_eq!(dry_json["dry_run"], true, "{prop}");
    assert_eq!(dry_json["provider"], "lab", "{prop}");
    assert_eq!(dry_json["preset"], "rtx5090", "{prop}");
    assert_eq!(dry_json["presets"], json!(["rtx5090"]), "{prop}");
    assert_eq!(dry_json["new"], 2, "{prop}");
    assert_eq!(dry_json["reusable_if_ready"], 0, "{prop}");
    assert_eq!(dry_json["max_lifetime_s"], 0, "{prop}");
    assert_eq!(dry_json["reservation"]["unit_micro"], BUDGET, "{prop}");
    assert_eq!(
        dry_json["reservation"]["additional_micro"],
        BUDGET * 2,
        "{prop}"
    );
    assert_eq!(
        dry_json["reservation"]["total_micro"],
        BUDGET * 2,
        "{prop}"
    );
    assert_eq!(
        dry_json["reservation"]["hourly_micro"],
        5_000_000,
        "{prop}"
    );
    assert!(dry_json.get("region").is_none(), "{prop}");
    assert_eq!(
        fs::read(ledger_path(&sb2, "lab"))?,
        before2,
        "{prop}: dry-run changed ledger"
    );
    assert!(
        !sb2.config_home.join("baku/workers.json").exists(),
        "{prop}: dry-run started broker trust"
    );
    assert!(
        !sb2.runtime_dir.join("farm").exists(),
        "{prop}: dry-run created broker runtime"
    );
    // Region fallbacks: env, CLI override, config file, and explicit rejection.
    let args = farm_up_args("rtx5090", "1", "600s", &["--dry-run"]);
    let env_out = sb2.ba_env(&args, &[("BAKU_CLOUD_REGION", Some("EU-RO-1,EU-NL-1"))])?;
    let env_json = parse_ok(&env_out, prop);
    assert_eq!(env_json["region"], "EU-RO-1,EU-NL-1", "{prop}");
    let args = farm_up_args(
        "rtx5090",
        "1",
        "600s",
        &["--cloud-region", "US-TX-3", "--dry-run"],
    );
    let cli_out = sb2.ba_env(&args, &[("BAKU_CLOUD_REGION", Some("EU-RO-1,EU-NL-1"))])?;
    let cli_json = parse_ok(&cli_out, prop);
    assert_eq!(cli_json["region"], "US-TX-3", "{prop}: CLI must override env");
    let config_path = sb2.config_home.join("baku/config.json");
    fs::write(&config_path, br#"{"cloud":{"region":"CA-MTL-1"}}"#)?;
    let args = farm_up_args("rtx5090", "1", "600s", &["--dry-run"]);
    let cfg_out = sb2.ba_env(&args, &[("BAKU_CLOUD_REGION", None)])?;
    let cfg_json = parse_ok(&cfg_out, prop);
    assert_eq!(cfg_json["region"], "CA-MTL-1", "{prop}: config region fallback");
    fs::remove_file(&config_path)?;

    // Max-usd and hourly/cumulative caps.
    let cap_args = farm_up_args(
        "rtx5090",
        "1",
        "600s",
        &["--max-usd", "2.50", "--dry-run"],
    );
    let cap_out = sb2.ba(&cap_args)?;
    let err = err_envelope(&cap_out, prop);
    assert!(
        err["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("cloud reservation exceeds --max-usd")),
        "{prop}: expected --max-usd cap rejection, got {err}"
    );
    let _ = install_lab(
        &sb2,
        Api::Runpod,
        &[
            "--max-instances",
            "2",
            "--max-usd-per-hour",
            "2.5",
            "--max-total-usd",
            "10",
        ],
        prop,
    );
    let hourly_args = farm_up_args("rtx5090", "2", "600s", &["--dry-run"]);
    let hourly = sb2.ba(&hourly_args)?;
    let err = err_envelope(&hourly, prop);
    assert!(
        err["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("cloud hourly spend limit exceeded")),
        "{prop}: expected hourly cap rejection, got {err}"
    );
    let _ = install_lab(
        &sb2,
        Api::Runpod,
        &[
            "--max-instances",
            "2",
            "--max-usd-per-hour",
            "10",
            "--max-total-usd",
            "3",
        ],
        prop,
    );
    let total_args = farm_up_args("rtx5090", "2", "600s", &["--dry-run"]);
    let total = sb2.ba(&total_args)?;
    let err = err_envelope(&total, prop);
    assert!(
        err["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("cloud cumulative spend limit exceeded")),
        "{prop}: expected cumulative cap rejection, got {err}"
    );
    // Finite lifetime changes reservation horizon and reports max_lifetime_s.
    let _ = install_lab(
        &sb2,
        Api::Runpod,
        &[
            "--max-instances",
            "2",
            "--max-usd-per-hour",
            "5",
            "--max-total-usd",
            "10",
            "--idle-shutdown-s",
            "30",
            "--max-lifetime-s",
            "60",
        ],
        prop,
    );
    let finite_args = farm_up_args("rtx5090", "2", "30s", &["--dry-run"]);
    let finite = sb2.ba(&finite_args)?;
    let finite_json = parse_ok(&finite, prop);
    assert_eq!(finite_json["max_lifetime_s"], 60, "{prop}");
    assert_eq!(finite_json["reservation"]["unit_micro"], 125_000, "{prop}");
    assert_eq!(
        finite_json["reservation"]["additional_micro"],
        250_000,
        "{prop}"
    );
    // Custom provider does not support placement overrides: explicit flag is refused.
    let unsupported_args = farm_up_args(
        "render",
        "1",
        "60s",
        &["--cloud-region", "EU-RO-1", "--dry-run"],
    );
    let unsupported = sb.ba(&unsupported_args)?;
    let err = err_envelope(&unsupported, prop);
    assert!(
        err["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("does not support --cloud-region")),
        "{prop}: expected unsupported region refusal, got {err}"
    );
    assert_eq!(mock.request_count(), 0, "{prop}");
    Ok(())
}

/// P-BB-25-4: shrinkable property for exact decimal USD parsing, duration
/// parsing, count bounds and dry-run reservation output over generated argv.
#[test]
fn p_bb_25_4_pbt_usd_duration_count_parsing() {
    let prop = "P-BB-25-4";
    let sb = Sandbox::new("pbt-parse").expect("sandbox");
    let _ = install_lab(&sb, Api::Custom, &["--max-instances", "8"], prop);
    let unit = charge_micro(2_500_000, 3600);
    bb_property(
        prop,
        14,
        gens::tuple((
            gens::i64_range(0..=1_000_000_000),
            gens::i32_range(0..=8),
            gens::i32_range(0..=5),
            gens::i32_range(-1..=12),
            gens::u32_range(0..=900),
            gens::bool(),
        )),
        |_cx, (whole, frac_len, form, count, keep, include_cap)| {
            let usd = match form {
                0 if frac_len == 0 => format!("{whole}"),
                0 => format!("{whole}.{}", "2".repeat(frac_len as usize)),
                1 => format!("{whole}."),
                2 => format!("{whole}.3e1"),
                3 => format!("-{whole}"),
                4 => format!("+{whole}"),
                _ => format!("{whole}.{}", "0".repeat(frac_len as usize)),
            };
            let keep_str = if keep == 0 {
                "0".to_owned()
            } else if keep == 899 {
                "99999999999999999999h".to_owned()
            } else if keep.is_multiple_of(5) && keep > 1 {
                format!("{keep}m")
            } else {
                format!("{keep}s")
            };
            let count_s = count.to_string();
            let mut args: Vec<String> = vec![
                "--session".into(),
                "film".into(),
                "farm".into(),
                "up".into(),
                "--provider".into(),
                "lab".into(),
                "--preset".into(),
                "render".into(),
                "--count".into(),
                count_s,
                "--keep-warm".into(),
                keep_str.clone(),
                "--dry-run".into(),
            ];
            if include_cap {
                args.push("--max-usd".into());
                args.push(usd.clone());
            }
            let refs: Vec<&str> = args.iter().map(String::as_str).collect();
            let out = sb.ba(&refs).expect("run farm up dry-run");
            let parse_usd_ok = parse_micro(&usd).is_some();
            let keep_s = parse_duration(&keep_str);
            let mut expected_ok = true;
            let mut expected_reason = "";
            if !(1..=32).contains(&count) {
                expected_ok = false;
            }
            // Dry-run preflight evaluates the reservation with render semantics
            // (keep-warm 0 is a valid no-warm duration); only values above the
            // idle_shutdown_s cap or unparseable/overflowing durations fail.
            if keep_s.is_none_or(|k| k > 600) {
                expected_ok = false;
            }
            if include_cap && !parse_usd_ok {
                expected_ok = false;
            }
            if expected_ok && count > 8 {
                expected_ok = false;
                expected_reason = "cloud instance limit exceeded";
            }
            if expected_ok
                && include_cap
                && let Some(cap) = parse_micro(&usd)
                && unit * (count as u64) > cap
            {
                expected_ok = false;
                expected_reason = "cloud reservation exceeds --max-usd";
            }
            if expected_ok {
                let v = parse_ok(&out, prop);
                prop_assert_eq!(v["new"].as_i64(), Some(i64::from(count)), "P-BB-25-4");
                prop_assert_eq!(v["preset"].as_str(), Some("render"), "P-BB-25-4");
                prop_assert_eq!(
                    v["reservation"]["unit_micro"].as_u64(),
                    Some(unit),
                    "P-BB-25-4"
                );
                prop_assert_eq!(
                    v["reservation"]["additional_micro"].as_u64(),
                    Some(unit * count as u64),
                    "P-BB-25-4"
                );
                prop_assert_eq!(
                    v["reservation"]["hourly_micro"].as_u64(),
                    Some(2_500_000 * count as u64),
                    "P-BB-25-4"
                );
            } else {
                let err = err_envelope(&out, prop);
                prop_assert_eq!(
                    err["error"]["code"].as_str(),
                    Some("VALIDATION_ERROR"),
                    "P-BB-25-4"
                );
                prop_assert_eq!(out.code, Some(2), "P-BB-25-4");
                if !expected_reason.is_empty() {
                    prop_assert!(
                        err["error"]["message"]
                            .as_str()
                            .is_some_and(|m| m.contains(expected_reason)),
                        "P-BB-25-4: expected reason {expected_reason}, got {err}"
                    );
                }
            }
        },
    )
    .check();
}

/// P-BB-25-4: shrinkable property over randomized provider limits verifying the
/// dry-run reservation formula and admission oracle exactly.
#[test]
fn p_bb_25_4_pbt_dry_run_reservation_math() {
    let prop = "P-BB-25-4";
    let sb = Sandbox::new("pbt-math").expect("sandbox");
    let base: Value = serde_json::from_str(CUSTOM_CONFIG).expect("custom json");
    bb_property(
        prop,
        10,
        gens::tuple((
            gens::i32_range(1..=5),
            gens::i32_range(0..=99),
            gens::u64_range(1..=5000),
            gens::i32_range(0..=3),
            gens::i32_range(1..=5),
            gens::i32_range(1..=4),
            gens::i32_range(0..=2),
        )),
        |_cx, (rate_whole, rate_frac, idle, life_kind, count, max_instances, cap_factor)| {
            let rate_usd = format!("{rate_whole}.{rate_frac:02}");
            let rate_micro = parse_micro(&rate_usd).expect("rate parses");
            let lifetime = if life_kind == 0 {
                0u64
            } else {
                idle.max(10) + (life_kind as u64) * 60
            };
            let reserve_s = if lifetime == 0 {
                idle.max(3600)
            } else {
                lifetime
            };
            let unit = charge_micro(rate_micro, reserve_s);
            let additional = unit * count as u64;
            let hourly = rate_micro * count as u64;
            let cap_micro = match cap_factor {
                0 => 1u64,
                1 => additional,
                _ => additional.saturating_mul(2),
            };
            let max_hourly = rate_micro * max_instances as u64;
            let mut config = base.clone();
            // Provider add normally fills these account/image settings from flags;
            // a directly written provider wrapper must include them for validation.
            config["api_key_env"] = json!(KEY_ENV);
            config["image"] = json!(IMAGE);
            config["limits"] = json!({
                "max_instances": max_instances,
                "max_usd_per_hour": usd_fixed(max_hourly),
                "max_total_usd": usd_fixed(cap_micro),
                "idle_shutdown_s": idle,
                "max_lifetime_s": lifetime,
            });
            config["presets"]["render"]["max_usd_per_hour"] = json!(rate_usd);
            write_provider_wrapper(&sb, "lab", &config).expect("write provider");
            let count_s = count.to_string();
            let idle_s = idle.to_string();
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
                    &idle_s,
                    "--dry-run",
                ])
                .expect("dry-run");
            let expected_ok =
                count <= max_instances && hourly <= max_hourly && additional <= cap_micro;
            if expected_ok {
                let v = parse_ok(&out, prop);
                prop_assert_eq!(
                    v["reservation"]["unit_micro"].as_u64(),
                    Some(unit),
                    "P-BB-25-4"
                );
                prop_assert_eq!(
                    v["reservation"]["additional_micro"].as_u64(),
                    Some(additional),
                    "P-BB-25-4"
                );
                prop_assert_eq!(
                    v["reservation"]["total_micro"].as_u64(),
                    Some(additional),
                    "P-BB-25-4"
                );
                prop_assert_eq!(
                    v["reservation"]["hourly_micro"].as_u64(),
                    Some(hourly),
                    "P-BB-25-4"
                );
                prop_assert_eq!(
                    v["max_lifetime_s"].as_u64(),
                    Some(lifetime),
                    "P-BB-25-4"
                );
                prop_assert_eq!(v["new"].as_i64(), Some(i64::from(count)), "P-BB-25-4");
            } else {
                let err = err_envelope(&out, prop);
                prop_assert_eq!(
                    err["error"]["code"].as_str(),
                    Some("VALIDATION_ERROR"),
                    "P-BB-25-4"
                );
                prop_assert_eq!(out.code, Some(2), "P-BB-25-4");
                let expected_fragment = if count > max_instances {
                    "cloud instance limit exceeded"
                } else {
                    "cloud cumulative spend limit exceeded"
                };
                prop_assert!(
                    err["error"]["message"]
                        .as_str()
                        .is_some_and(|m| m.contains(expected_fragment)),
                    "P-BB-25-4: expected {expected_fragment}, got {err}"
                );
            }
        },
    )
    .check();
}

/// P-BB-25-5 / P-BB-25-6: stock release `ba` ignores BAKU_FARM_MOCK_HTTP and
/// blocks the documentation custom origin at the resolver, with zero requests
/// reaching the loopback mock server and zero internet calls.
#[test]
fn p_bb_25_6_stock_release_blocks_gateway_and_ignores_mock() -> Result<()> {
    let prop = "P-BB-25-6";
    let sb = Sandbox::new("t25-stock-gateway")?;
    if ba_tear_bb::binary_supports_cloud_mock(&sb.bins) {
        eprintln!("[skip] {prop}: BA_TEAR_BIN_DIR includes BAKU_FARM_MOCK_HTTP; pass a stock release --bin-dir with --cloud-bin-dir to verify stock refusal");
        return Ok(());
    }
    sb.write_farm_policy(&json!({"loopback": true, "device": "CPU"}))?;
    let mock = MockHttpServer::start(|_req| {
        HttpAction::Reply(HttpResponse::json(
            200,
            &json!({"detail": "unexpected mock hit"}),
        ))
    })?;
    let custom_path = sb.write_file("custom-provider.json", CUSTOM_CONFIG)?;
    let custom_s = custom_path.to_string_lossy().into_owned();
    let add = sb.ba(&[
        "--session",
        "film",
        "farm",
        "provider",
        "add",
        "lab",
        "--file",
        &custom_s,
        "--origin",
        "https://gateway.example.com",
        "--api-key-env",
        KEY_ENV,
        "--image",
        IMAGE,
        "--funding-project",
        "isolated",
    ])?;
    assert_eq!(parse_ok(&add, prop), json!({"installed": "lab"}));
    let mock_hp = mock.host_port();
    let out = sb.ba_env(
        &[
            "--session",
            "film",
            "farm",
            "up",
            "--provider",
            "lab",
            "--preset",
            "render",
            "--count",
            "1",
            "--keep-warm",
            "60s",
        ],
        &[
            ("BAKU_FARM_MOCK_HTTP", Some(mock_hp.as_str())),
            (KEY_ENV, Some(KEY)),
        ],
    )?;
    let err = err_envelope(&out, prop);
    out.assert_exit(prop, 2);
    assert!(
        err["error"]["message"].as_str().is_some_and(|m| !m.is_empty()),
        "{prop}: missing error message"
    );
    assert_eq!(
        mock.request_count(),
        0,
        "{prop}: stock release must ignore BAKU_FARM_MOCK_HTTP"
    );
    assert!(
        !out.stdout.contains(KEY) && !out.stderr.contains(KEY),
        "{prop}"
    );
    let ledger = read_ledger(&sb, "lab")?;
    assert_eq!(ledger["instances"], json!([]), "{prop}");
    assert_eq!(ledger["spent_micro"], 0, "{prop}");
    let status = farm_status(&sb, prop);
    assert_eq!(status["instances"], json!([]), "{prop}");
    Ok(())
}

// ---------------------------------------------------------------------------
// Loopback provider HTTP stand-in (RunPod / Shadeform / HuggingFace / Custom)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Api {
    Runpod,
    Shadeform,
    Huggingface,
    Custom,
}

impl Api {
    const ALL: [Self; 4] = [
        Self::Runpod,
        Self::Shadeform,
        Self::Huggingface,
        Self::Custom,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Runpod => "runpod",
            Self::Shadeform => "shadeform",
            Self::Huggingface => "huggingface",
            Self::Custom => "custom",
        }
    }

    fn preset(self) -> &'static str {
        match self {
            Self::Runpod => "rtx5090",
            Self::Shadeform | Self::Huggingface => "l40s",
            Self::Custom => "render",
        }
    }

    fn id(self, n: usize) -> String {
        match self {
            Self::Runpod => format!("mockpod{n:07}"),
            Self::Shadeform => format!("00000000-0000-4000-8000-{n:012}"),
            Self::Huggingface => format!("{n:024x}"),
            Self::Custom => format!("lease-{n}"),
        }
    }

    fn operation(self, method: &str, target: &str, body: Option<Value>) -> Result<Operation> {
        if method == "POST" {
            let create_path = match self {
                Self::Runpod => "/v2/pods",
                Self::Shadeform => "/v1/instances/create",
                Self::Huggingface => "/api/jobs/isolated",
                Self::Custom => "/v1/leases",
            };
            if target == create_path {
                return self.create(body.context("missing create body")?);
            }
        }
        ensure!(body.is_none(), "only create has a request body");
        match self {
            Self::Runpod => {
                if method == "GET"
                    && let Some(gpu_enc) = target.strip_prefix("/v2/catalog/gpus/")
                {
                    return Ok(Operation::Quote(gpu_enc.replace("%20", " ")));
                }
                if method == "GET" && target == "/v2/pods" {
                    return Ok(Operation::List(None));
                }
                let rest = target.strip_prefix("/v2/pods/").context("bad request route")?;
                if method == "GET" {
                    return Ok(Operation::Status(rest.into()));
                }
                if method == "DELETE" {
                    return Ok(Operation::Delete(rest.into()));
                }
            }
            Self::Shadeform => {
                const QUOTE: &str = "/v1/instances/types?cloud=massedcompute&region=desmoines-usa-1&shade_instance_type=L40S&num_gpus=1&shade_cloud=true";
                if method == "GET" && target == QUOTE {
                    return Ok(Operation::Quote(GPU.to_owned()));
                }
                if method == "GET" && target == "/v1/instances?limit=100" {
                    return Ok(Operation::List(None));
                }
                let rest = target
                    .strip_prefix("/v1/instances/")
                    .context("bad request route")?;
                if method == "GET"
                    && let Some(id) = rest.strip_suffix("/info")
                {
                    return Ok(Operation::Status(id.into()));
                }
                if method == "POST"
                    && let Some(id) = rest.strip_suffix("/delete")
                {
                    return Ok(Operation::Delete(id.into()));
                }
            }
            Self::Huggingface => {
                if method == "GET" && target == "/api/jobs/hardware" {
                    return Ok(Operation::Quote(GPU.to_owned()));
                }
                if method == "GET"
                    && let Some(tag) = target.strip_prefix("/api/jobs/isolated?label=baku%3D")
                {
                    ensure!(valid_tag(tag), "bad label filter");
                    return Ok(Operation::List(Some(tag.into())));
                }
                let rest = target
                    .strip_prefix("/api/jobs/isolated/")
                    .context("bad request route")?;
                if method == "GET" {
                    return Ok(Operation::Status(rest.into()));
                }
                if method == "POST"
                    && let Some(id) = rest.strip_suffix("/cancel")
                {
                    return Ok(Operation::Delete(id.into()));
                }
            }
            Self::Custom => {
                if method == "GET" && target == "/v1/rates/render" {
                    return Ok(Operation::Quote(GPU.to_owned()));
                }
                if method == "GET" && target == "/v1/leases" {
                    return Ok(Operation::List(None));
                }
                let rest = target
                    .strip_prefix("/v1/leases/")
                    .context("bad request route")?;
                if method == "GET" {
                    return Ok(Operation::Status(rest.into()));
                }
                if method == "DELETE" {
                    return Ok(Operation::Delete(rest.into()));
                }
            }
        }
        bail!("bad resource route or verb")
    }

    fn create(self, body: Value) -> Result<Operation> {
        let (name, private) = match self {
            Self::Runpod => ("/name", "/env/BAKU_JOIN_TOKEN"),
            Self::Shadeform => (
                "/name",
                "/launch_configuration/docker_configuration/envs/0/value",
            ),
            Self::Huggingface => ("/labels/baku", "/secrets/BAKU_JOIN_TOKEN"),
            Self::Custom => ("/tag", "/secrets/BAKU_JOIN_TOKEN"),
        };
        let tag = body
            .pointer(name)
            .and_then(Value::as_str)
            .context("missing tag")?
            .to_owned();
        let token = body
            .pointer(private)
            .and_then(Value::as_str)
            .context("missing private env")?
            .to_owned();
        ensure!(
            valid_tag(&tag) && token.starts_with("bkt1_") && token.len() <= 8192,
            "invalid tag or bootstrap"
        );
        let req_gpu = match self {
            Self::Runpod => body
                .pointer("/gpu/id")
                .and_then(Value::as_str)
                .unwrap_or(GPU)
                .to_owned(),
            Self::Shadeform => "L40S".to_owned(),
            Self::Huggingface => "l40sx1".to_owned(),
            Self::Custom => "render".to_owned(),
        };
        let expected = match self {
            Self::Runpod => json!({
                "name": tag,
                "image": IMAGE,
                "env": {"BAKU_JOIN_TOKEN": token},
                "gpu": {"id": req_gpu, "count": 1},
                "cloud": "SECURE",
                "disk": 50,
                "ports": [],
                "restarts": {"policy": "NEVER", "terminateOnExit": true}
            }),
            Self::Shadeform => json!({
                "name": tag,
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
                        "envs": [{"name": "BAKU_JOIN_TOKEN", "value": token}]
                    }
                }
            }),
            Self::Huggingface => json!({
                "dockerImage": IMAGE,
                "flavor": "l40sx1",
                "secrets": {"BAKU_JOIN_TOKEN": token},
                "labels": {"baku": tag},
                "attempts": 1
            }),
            Self::Custom => json!({
                "tag": tag,
                "sku": "render",
                "disk_gb": 80,
                "image": IMAGE,
                "secrets": {"BAKU_JOIN_TOKEN": token},
                "budget_micro_usd": BUDGET
            }),
        };
        ensure!(
            body == expected,
            "create payload does not match provider contract"
        );
        Ok(Operation::Create {
            tag,
            token,
            gpu: req_gpu,
        })
    }

    fn quote_for(self, gpu: &str) -> Value {
        match self {
            Self::Runpod => {
                let (mem, price) = match gpu {
                    "NVIDIA GeForce RTX 4090" => (24, 0.69),
                    "NVIDIA L40S" => (48, 1.14),
                    _ => (32, 0.89),
                };
                json!({"id": gpu, "memory": mem, "secure": true, "price": {"secure": price}})
            }
            Self::Shadeform => json!({"instance_types": [{
                "cloud": "massedcompute",
                "shade_instance_type": "L40S",
                "num_gpus": 1,
                "configuration": {"vram_per_gpu_in_gb": 48},
                "deployment_type": "vm",
                "hourly_price": 135,
                "availability": [{
                    "region": "desmoines-usa-1",
                    "rental_type": "on_demand",
                    "available": true
                }]
            }]}),
            Self::Huggingface => json!([{
                "name": "l40sx1",
                "accelerator": {"quantity": "1", "type": "gpu", "vram": "48 GB"},
                "unitLabel": "minute",
                "unitCostMicroUSD": 30000
            }]),
            Self::Custom => json!({"sku": "render", "vram_gb": 96, "hourly_micro_usd": 1550000}),
        }
    }

    fn list(self, rows: Vec<Value>) -> Value {
        match self {
            Self::Runpod => {
                json!({"pods": rows, "pagination": {"hasNextPage": false, "nextCursor": null}})
            }
            Self::Shadeform => json!({"instances": rows, "total": rows.len()}),
            Self::Huggingface | Self::Custom => Value::Array(rows),
        }
    }

    fn created_gpu(self, id: &str, tag: &str, gpu: &str) -> Value {
        if self == Self::Shadeform {
            json!({"id": id, "status": "creating"})
        } else {
            self.row_gpu(id, tag, gpu)
        }
    }

    fn row_gpu(self, id: &str, tag: &str, gpu: &str) -> Value {
        match self {
            Self::Runpod => {
                let cost = match gpu {
                    "NVIDIA GeForce RTX 4090" => 0.69,
                    "NVIDIA L40S" => 1.14,
                    _ => 0.89,
                };
                json!({
                    "id": id,
                    "name": tag,
                    "gpu": {"id": gpu, "count": 1},
                    "cloud": "SECURE",
                    "cost": cost,
                    "status": "RUNNING"
                })
            }
            Self::Shadeform => json!({
                "id": id,
                "name": tag,
                "status": "active",
                "shade_cloud": true
            }),
            Self::Huggingface => json!({
                "id": id,
                "labels": {"baku": tag},
                "flavor": "l40sx1",
                "owner": {"name": "isolated"},
                "status": {"stage": "RUNNING"}
            }),
            Self::Custom => json!({"id": id, "tag": tag, "sku": "render", "status": "active"}),
        }
    }
}

#[derive(Clone, Debug)]
enum Operation {
    Quote(String),
    Create {
        tag: String,
        token: String,
        gpu: String,
    },
    List(Option<String>),
    Status(String),
    Delete(String),
}

fn valid_tag(tag: &str) -> bool {
    let hex = |s: &str, n: usize| {
        s.len() == n
            && s.bytes()
                .all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f'))
    };
    tag.strip_prefix("ba-")
        .and_then(|s| s.split_once('-'))
        .is_some_and(|(a, b)| hex(a, 12) && hex(b, 16))
}

#[derive(Default, Clone, Copy, Debug)]
struct Counts {
    requests: usize,
    quotes: usize,
    creates: usize,
    lists: usize,
    statuses: usize,
    deletes: usize,
    confirmed: usize,
    conflicts: usize,
    accepted: usize,
}

struct Pod {
    sb: Sandbox,
    child: Child,
    pid: u32,
    killed: bool,
}

impl Pod {
    fn spawn(bins: &Bins, token: &str, gpu: bool) -> Result<Self> {
        let sb = Sandbox::with_opts(
            "t25-pod",
            SandboxOpts {
                bins: Some(bins.clone()),
                gpu,
                timeout: Some(Duration::from_secs(30)),
                ..SandboxOpts::default()
            },
        )?;
        let device = if gpu { "OPTIX" } else { "CPU" };
        sb.write_farm_policy(&json!({"loopback": true, "device": device}))?;
        let log_path = sb.logs_dir.join("pod.log");
        let log = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)?;
        let mut cmd = sb.ba_cmd();
        cmd.args(["worker", "join", "--token", "--ephemeral"])
            .env("BAKU_JOIN_TOKEN", token)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::from(log));
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }
        let child = cmd.spawn().context("spawn loopback pod worker")?;
        let pid = child.id();
        Ok(Self {
            sb,
            child,
            pid,
            killed: false,
        })
    }

    fn kill(&mut self) {
        if self.killed {
            return;
        }
        self.killed = true;
        if let Ok(pgid) = i32::try_from(self.pid)
            && pgid > 1
        {
            // SAFETY: this child leads its own process group; it has not been reaped yet.
            unsafe {
                libc::killpg(pgid, libc::SIGKILL);
            }
        }
        let _ = self.child.wait();
        self.sb.stop_all();
    }
}

impl Drop for Pod {
    fn drop(&mut self) {
        self.kill();
    }
}

struct Machine {
    id: String,
    tag: String,
    gpu: String,
    pod: Option<Pod>,
    pid: u32,
}

struct MockState {
    api: Api,
    bins: Bins,
    gpu: bool,
    expected_host: String,
    counts: Counts,
    machines: Vec<Machine>,
    attempted_gpus: Vec<String>,
    stockout: BTreeMap<String, (u16, String)>,
    create_fault: Option<(u16, String)>,
    lose_next: bool,
    hidden: bool,
    missing_detail: bool,
    delayed_delete: bool,
    conflict: bool,
    contract_errors: Vec<String>,
}

struct CloudMock {
    server: MockHttpServer,
    state: Arc<Mutex<MockState>>,
}

impl CloudMock {
    fn new(api: Api, bins: Bins, gpu: bool) -> Result<Self> {
        let state = Arc::new(Mutex::new(MockState {
            api,
            bins,
            gpu,
            expected_host: String::new(),
            counts: Counts::default(),
            machines: Vec::new(),
            attempted_gpus: Vec::new(),
            stockout: BTreeMap::new(),
            create_fault: None,
            lose_next: false,
            hidden: false,
            missing_detail: false,
            delayed_delete: false,
            conflict: false,
            contract_errors: Vec::new(),
        }));
        let shared = Arc::clone(&state);
        let server = MockHttpServer::start(move |req| {
            match shared.lock() {
                Ok(mut guard) => guard.handle(req),
                Err(_) => HttpAction::Reply(HttpResponse::json(
                    500,
                    &json!({"detail": "poisoned mock state"}),
                )),
            }
        })?;
        let host = server.host_port();
        if let Ok(mut guard) = state.lock() {
            guard.expected_host = host;
        }
        Ok(Self { server, state })
    }

    fn host_port(&self) -> String {
        self.server.host_port()
    }

    fn lock(&self) -> MutexGuard<'_, MockState> {
        self.state.lock().expect("mock state lock")
    }

    fn counts(&self) -> Counts {
        self.lock().counts
    }

    fn attempted_gpus(&self) -> Vec<String> {
        self.lock().attempted_gpus.clone()
    }

    fn contract_errors(&self) -> Vec<String> {
        self.lock().contract_errors.clone()
    }

    fn assert_clean(&self, prop: &str) {
        let errs = self.contract_errors();
        assert!(errs.is_empty(), "{prop}: mock wire contract errors: {errs:?}");
    }

    fn lose_response(&self) {
        self.lock().lose_next = true;
    }

    fn create_status(&self, code: u16, detail: &str) {
        let template = serde_json::to_string(&json!({"detail": detail})).expect("template");
        self.lock().create_fault = Some((code, template));
    }

    fn create_raw(&self, code: u16, template: &str) {
        self.lock().create_fault = Some((code, template.to_owned()));
    }

    fn stockout_gpu(&self, gpu: &str, code: u16, detail: &str) {
        let template = serde_json::to_string(&json!({"detail": detail})).expect("template");
        self.lock()
            .stockout
            .insert(gpu.to_owned(), (code, template));
    }

    fn publish(&self) {
        self.lock().hidden = false;
    }

    fn conflict(&self, on: bool) {
        self.lock().conflict = on;
    }

    fn missing_detail(&self, on: bool) {
        self.lock().missing_detail = on;
    }

    fn delay_delete(&self) {
        let mut state = self.lock();
        state.hidden = true;
        state.delayed_delete = true;
    }

    fn machines_with_pods(&self) -> usize {
        self.lock()
            .machines
            .iter()
            .filter(|m| m.pod.is_some())
            .count()
    }

    fn all_recorded_pids_dead(&self) -> bool {
        self.lock()
            .machines
            .iter()
            .all(|m| !process_alive(m.pid))
    }
}

impl Drop for CloudMock {
    fn drop(&mut self) {
        if let Ok(mut state) = self.state.lock() {
            for machine in &mut state.machines {
                let _ = machine.pod.take();
            }
        }
    }
}

impl MockState {
    fn reject(&mut self, message: String) -> HttpAction {
        self.contract_errors.push(message.clone());
        HttpAction::Reply(HttpResponse::json(400, &json!({"detail": message})))
    }

    fn validate_headers(&self, req: &HttpRequest) -> Result<()> {
        ensure!(
            req.header("host") == Some(self.expected_host.as_str()),
            "unexpected Host header"
        );
        ensure!(
            req.header("accept")
                .is_some_and(|v| v.contains("application/json")),
            "missing Accept application/json"
        );
        match self.api {
            Api::Shadeform => ensure!(
                req.header("x-api-key") == Some(KEY),
                "wrong x-api-key header"
            ),
            _ => {
                let expected = format!("Bearer {KEY}");
                ensure!(
                    req.header("authorization") == Some(expected.as_str()),
                    "wrong Authorization header"
                );
            }
        }
        if req.method == "POST" {
            if req.body.is_empty() {
                ensure!(
                    req.header("content-length") == Some("0"),
                    "POST without body requires Content-Length: 0"
                );
            } else {
                ensure!(
                    req.header("content-type")
                        .is_some_and(|v| v.starts_with("application/json")),
                    "POST body requires Content-Type application/json"
                );
            }
        }
        ensure!(
            !req.body.windows(KEY.len()).any(|w| w == KEY.as_bytes()),
            "credential in request body"
        );
        Ok(())
    }

    fn handle(&mut self, req: &HttpRequest) -> HttpAction {
        self.counts.requests += 1;
        if let Err(err) = self.validate_headers(req) {
            return self.reject(format!("{err:#}"));
        }
        let body = if req.body.is_empty() {
            None
        } else {
            match req.json() {
                Ok(value) => Some(value),
                Err(err) => return self.reject(format!("invalid request JSON: {err:#}")),
            }
        };
        let op = match self.api.operation(&req.method, &req.target, body) {
            Ok(op) => op,
            Err(err) => return self.reject(format!("{err:#}")),
        };
        match op {
            Operation::Quote(gpu) => {
                self.counts.quotes += 1;
                HttpAction::Reply(HttpResponse::json(200, &self.api.quote_for(&gpu)))
            }
            Operation::Create { tag, token, gpu } => {
                self.attempted_gpus.push(gpu.clone());
                if let Some((code, template)) = self.stockout.get(&gpu).cloned() {
                    let body = template.replace("{token}", &token);
                    return HttpAction::Reply(HttpResponse::bytes(
                        code,
                        "application/json",
                        body.into_bytes(),
                    ));
                }
                if let Some((code, template)) = self.create_fault.clone() {
                    let body = template.replace("{token}", &token);
                    return HttpAction::Reply(HttpResponse::bytes(
                        code,
                        "application/json",
                        body.into_bytes(),
                    ));
                }
                let pod = match Pod::spawn(&self.bins, &token, self.gpu) {
                    Ok(pod) => pod,
                    Err(err) => {
                        return self.reject(format!("pod spawn failed: {err:#}"));
                    }
                };
                let pid = pod.pid;
                let id = self.api.id(self.machines.len() + 1);
                let reply = self.api.created_gpu(&id, &tag, &gpu);
                self.machines.push(Machine {
                    id,
                    tag,
                    gpu,
                    pod: Some(pod),
                    pid,
                });
                self.counts.creates += 1;
                if std::mem::take(&mut self.lose_next) {
                    self.hidden = true;
                    return HttpAction::DropConnection;
                }
                HttpAction::Reply(HttpResponse::json(200, &reply))
            }
            Operation::List(tag) => {
                self.counts.lists += 1;
                let mut rows = Vec::new();
                if tag.is_none()
                    && let Some(m) = self.machines.first()
                {
                    rows.push(
                        self.api
                            .row_gpu(&self.api.id(999), &format!("{}0", m.tag), &m.gpu),
                    );
                }
                for m in &self.machines {
                    if !self.hidden
                        && m.pod.is_some()
                        && tag.as_ref().is_none_or(|t| t == &m.tag)
                    {
                        rows.push(self.api.row_gpu(&m.id, &m.tag, &m.gpu));
                    }
                }
                HttpAction::Reply(HttpResponse::json(200, &self.api.list(rows)))
            }
            Operation::Status(id) => {
                self.counts.statuses += 1;
                if self.missing_detail {
                    return HttpAction::Reply(HttpResponse::json(404, &Value::Null));
                }
                let Some(machine) = self.machines.iter().find(|m| m.id == id) else {
                    return self.reject(format!("status for foreign id {id}"));
                };
                if machine.pod.is_none() {
                    self.counts.confirmed += 1;
                    return HttpAction::Reply(HttpResponse::json(404, &Value::Null));
                }
                let row = self.api.row_gpu(&machine.id, &machine.tag, &machine.gpu);
                HttpAction::Reply(HttpResponse::json(200, &row))
            }
            Operation::Delete(id) => {
                let Some(idx) = self.machines.iter().position(|m| m.id == id) else {
                    return self.reject(format!("delete for foreign id {id}"));
                };
                if self.conflict {
                    self.counts.conflicts += 1;
                    return HttpAction::Reply(HttpResponse::json(
                        409,
                        &json!({"detail": "still creating"}),
                    ));
                }
                if self.delayed_delete {
                    self.delayed_delete = false;
                    self.hidden = false;
                    self.missing_detail = true;
                    self.counts.accepted += 1;
                    return HttpAction::Reply(HttpResponse::json(202, &json!({"status": "queued"})));
                }
                if self.machines[idx].pod.take().is_none() {
                    return self.reject(format!("duplicate delete {id}"));
                }
                self.counts.deletes += 1;
                HttpAction::Reply(HttpResponse::empty(204))
            }
        }
    }
}

fn new_cloud_home(label: &str, bins: &Bins, mock: &CloudMock) -> Result<Sandbox> {
    let mut sb = Sandbox::with_opts(
        label,
        SandboxOpts {
            bins: Some(bins.clone()),
            extra_env: vec![
                ("BAKU_FARM_MOCK_HTTP".to_owned(), mock.host_port()),
                (KEY_ENV.to_owned(), KEY.to_owned()),
            ],
            timeout: Some(Duration::from_secs(90)),
            ..SandboxOpts::default()
        },
    )?;
    sb.write_farm_policy(&json!({"loopback": true, "device": "CPU"}))?;
    let studio = sb.root.join("studio");
    fs::create_dir_all(&studio)?;
    sb.extra_env.push((
        "BAKU_FARM_ASSET_ROOT".to_owned(),
        studio.to_string_lossy().into_owned(),
    ));
    Ok(sb)
}

fn classify_transient(code: u16, detail: &str) -> bool {
    if !matches!(code, 400 | 429 | 503) {
        return false;
    }
    let lower = detail.to_ascii_lowercase();
    if ["fund", "balance", "credit", "billing", "payment"]
        .iter()
        .any(|w| lower.contains(w))
    {
        return false;
    }
    let capacity = [
        "does not have the resources to deploy",
        "does not have the resources",
        "try a different machine",
        "no longer any instances available",
        "no longer any instances",
        "no available",
        "no instances",
        "no machines",
        "not available",
        "not enough resources",
        "not enough free",
        "out of stock",
        "capacity",
        "supply",
        "insufficient",
    ]
    .iter()
    .any(|needle| lower.contains(needle));
    capacity || (code == 400 && lower.contains("unavailable"))
}

// ---------------------------------------------------------------------------
// Tier B — cloud-mock tests (ignored unless BA_TEAR_CLOUD_MOCK=1)
// ---------------------------------------------------------------------------

/// P-BB-25-6 / P-BB-25-9: exact wire contract, headers, create body and ledger
/// lifecycle across all four providers: up, status, reuse, down -> zero pods,
/// zero worker processes, redacted CLI output and empty settled ledger.
#[test]
#[ignore = "cloud-mock"]
fn cloud_mock_25_6_provider_wire_contracts_and_ledger_lifecycle() -> Result<()> {
    let prop = "P-BB-25-6";
    let bins = require_cloud_mock(prop);
    for api in Api::ALL {
        let mock = CloudMock::new(api, bins.clone(), false)?;
        let sb = new_cloud_home(&format!("t25-wire-{}", api.name()), &bins, &mock)?;
        let installed = install_lab(&sb, api, &["--max-instances", "2"], prop);
        assert_eq!(installed["installed"], "lab", "{prop}: {}", api.name());
        let args = farm_up_args(api.preset(), "1", "150s", &[]);
        let up = sb.ba(&args)?;
        assert_redacted(&up, prop);
        let up_json = parse_ok(&up, prop);
        assert_eq!(up_json["provider"], "lab", "{prop}: {}", api.name());
        assert_eq!(up_json["created"], 1, "{prop}: {}", api.name());
        assert_eq!(up_json["reused"], 0, "{prop}: {}", api.name());
        let invites = up_json["invites"].clone();
        let invite = invites[0].as_str().expect("invite string").to_owned();
        assert_eq!(invite.len(), 32, "{prop}: {}", api.name());
        assert!(
            invite
                .bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
            "{prop}: invite not lowercase 32hex"
        );
        let counts = mock.counts();
        assert_eq!(counts.quotes, 1, "{prop}: quote count for {}", api.name());
        assert_eq!(counts.creates, 1, "{prop}: create count for {}", api.name());
        assert!(counts.requests >= 2, "{prop}: requests");
        assert_eq!(mock.machines_with_pods(), 1, "{prop}: pod not live for {}", api.name());
        mock.assert_clean(prop);

        let st = farm_status(&sb, prop);
        let rows = st["instances"].as_array().expect("instances array");
        assert_eq!(rows.len(), 1, "{prop}: {}", api.name());
        assert_eq!(rows[0]["invite"], invite.as_str(), "{prop}");
        assert_eq!(rows[0]["preset"], api.preset(), "{prop}");
        assert_eq!(rows[0]["retiring"], false, "{prop}");
        assert_eq!(st["spent_micro"], 0, "{prop}");
        let id = rows[0]["id"].as_str().expect("provider id").to_owned();
        assert!(!id.is_empty(), "{prop}");
        let ledger = read_ledger(&sb, "lab")?;
        assert_eq!(
            ledger["instances"].as_array().map(Vec::len),
            Some(1),
            "{prop}: raw ledger"
        );

        // Reuse the warm pod without any new provider create.
        let again = sb.ba(&args)?;
        assert_redacted(&again, prop);
        let again_json = parse_ok(&again, prop);
        assert_eq!(again_json["created"], 0, "{prop}: reuse for {}", api.name());
        assert_eq!(again_json["reused"], 1, "{prop}: reuse for {}", api.name());
        assert_eq!(again_json["invites"], invites, "{prop}: invites changed");
        assert_eq!(mock.counts().creates, 1, "{prop}: reuse issued create");
        assert_eq!(mock.machines_with_pods(), 1, "{prop}");

        let down = farm_down(&sb);
        assert_redacted(&down, prop);
        let down_json = parse_ok(&down, prop);
        assert_eq!(down_json["instances"], json!([]), "{prop}: {}", api.name());
        let spent = down_json["spent_micro"].as_u64().expect("spent");
        assert!(spent > 0, "{prop}: spent_micro did not settle");
        let counts = mock.counts();
        assert_eq!(counts.creates, 1, "{prop}: {}", api.name());
        assert_eq!(counts.deletes, 1, "{prop}: delete count for {}", api.name());
        assert!(counts.confirmed >= 1, "{prop}: termination not confirmed");
        assert_eq!(mock.machines_with_pods(), 0, "{prop}: pod still live after down");
        assert!(
            mock.all_recorded_pids_dead(),
            "{prop}: {} worker process still alive",
            api.name()
        );
        let ledger = read_ledger(&sb, "lab")?;
        assert_eq!(ledger["instances"], json!([]), "{prop}");
        assert_eq!(ledger["spent_micro"], spent, "{prop}");
        assert!(no_use_locks(&sb), "{prop}: orphan .use lock left after down");
        mock.assert_clean(prop);
        let provider_raw = fs::read_to_string(sb.config_home.join("baku/farm/providers/lab.json"))?;
        assert!(!provider_raw.contains(KEY), "{prop}: key stored on disk");
        sb.shutdown_session("film");
    }
    Ok(())
}

/// P-BB-25-6: HTTP malformed/pagination/redirect responses are rejected without
/// following links or creating reservations, and provider errors are bounded and
/// redacted of credentials and bootstrap tokens.
#[test]
#[ignore = "cloud-mock"]
fn cloud_mock_25_6_http_strictness_and_error_redaction() -> Result<()> {
    let prop = "P-BB-25-6";
    let bins = require_cloud_mock(prop);
    let counter = Arc::new(Mutex::new(0usize));
    let counter_c = Arc::clone(&counter);
    let strict = MockHttpServer::start(move |_req| {
        let mut idx = counter_c.lock().expect("counter");
        let current = *idx;
        *idx += 1;
        let valid = json!({"sku": "render", "vram_gb": 96, "hourly_micro_usd": 1550000});
        match current {
            0 => HttpAction::Reply(HttpResponse::json(206, &valid)),
            1 => HttpAction::Reply(
                HttpResponse::json(302, &json!({"location": "https://evil.example"}))
                    .with_header("Location", "https://evil.example/next"),
            ),
            2 => HttpAction::Reply(
                HttpResponse::json(200, &valid)
                    .with_header("Link", "<https://evil.example/next>; rel=next"),
            ),
            3 => HttpAction::Reply(
                HttpResponse::json(200, &valid)
                    .with_header("Content-Range", "bytes 0-10/100"),
            ),
            4 => HttpAction::Reply(HttpResponse::bytes(
                200,
                "application/json",
                br#"{"sku":"render","sku":"render","vram_gb":96,"hourly_micro_usd":1550000}"#.to_vec(),
            )),
            5 => HttpAction::Reply(HttpResponse::bytes(
                200,
                "application/json",
                br#"{"sku":"render","vram_gb":96,"hourly_micro_usd":1550000} trailing"#.to_vec(),
            )),
            6 => HttpAction::Reply(HttpResponse::bytes(
                200,
                "application/json",
                br#"{"sku":"render","vram_gb":96,"hourly_micro_usd":9007199254740992}"#.to_vec(),
            )),
            7 => HttpAction::Reply(HttpResponse::json(
                200,
                &json!({"sku": "wrong", "vram_gb": 96, "hourly_micro_usd": 1550000}),
            )),
            _ => HttpAction::Reply(HttpResponse::json(500, &json!({"detail": "extra request"}))),
        }
    })?;
    let sb = Sandbox::with_opts(
        "t25-strict",
        SandboxOpts {
            bins: Some(bins.clone()),
            extra_env: vec![
                ("BAKU_FARM_MOCK_HTTP".to_owned(), strict.host_port()),
                (KEY_ENV.to_owned(), KEY.to_owned()),
            ],
            timeout: Some(Duration::from_secs(60)),
            ..SandboxOpts::default()
        },
    )?;
    sb.write_farm_policy(&json!({"loopback": true, "device": "CPU"}))?;
    let _ = install_lab(&sb, Api::Custom, &[], prop);
    let expected = [
        "incomplete or paginated provider response",
        "provider rejected the request",
        "incomplete or paginated provider response",
        "incomplete or paginated provider response",
        "invalid provider JSON",
        "invalid provider JSON",
        "invalid provider JSON",
        "no matching provider offer",
    ];
    for (idx, fragment) in expected.iter().enumerate() {
        let args = farm_up_args("render", "1", "60s", &[]);
        let out = sb.ba(&args)?;
        let err = err_envelope(&out, prop);
        assert_eq!(err["error"]["code"], "VALIDATION_ERROR", "{prop}: case {idx}");
        out.assert_exit(prop, 2);
        assert!(
            err["error"]["message"]
                .as_str()
                .is_some_and(|m| m.contains(fragment)),
            "{prop}: case {idx} expected '{fragment}', got {err}"
        );
        let ledger = read_ledger(&sb, "lab")?;
        assert_eq!(ledger["instances"], json!([]), "{prop}: case {idx}");
        assert_eq!(ledger["spent_micro"], 0, "{prop}: case {idx}");
    }
    assert_eq!(
        strict.request_count(),
        expected.len(),
        "{prop}: redirect/retry must not add requests"
    );
    let requests = strict.requests();
    assert_eq!(requests[0].method, "GET", "{prop}");
    assert_eq!(requests[0].path, "/v1/rates/render", "{prop}");
    let bearer = format!("Bearer {KEY}");
    assert_eq!(
        requests[0].header("authorization"),
        Some(bearer.as_str()),
        "{prop}: auth header"
    );
    assert!(
        requests[0].header("content-type").is_none(),
        "{prop}: GET must not carry a content type"
    );

    // Provider error bodies: allowlisted fields only, secrets redacted, bounded.
    let mock = CloudMock::new(Api::Runpod, bins.clone(), false)?;
    let sb2 = new_cloud_home("t25-redact", &bins, &mock)?;
    let _ = install_lab(&sb2, Api::Runpod, &[], prop);
    let template = serde_json::to_string(&json!({
        "detail": format!(
            "no available instances {{token}} baku-mock-key billing balance {} TAILMARKER",
            "padding ".repeat(40)
        ),
        "error": {"message": "nested note baku-mock-key"},
        "secret": "hidden-field-value"
    }))?;
    mock.create_raw(422, &template);
    let args = farm_up_args("rtx5090", "1", "60s", &[]);
    let out = sb2.ba(&args)?;
    let err = err_envelope(&out, prop);
    let message = err["error"]["message"].as_str().expect("message");
    assert!(
        message.contains("provider refused create (HTTP 422)"),
        "{prop}: missing refusal prefix: {message}"
    );
    assert!(
        message.contains("no available instances") && message.contains("billing balance"),
        "{prop}: allowlisted detail missing: {message}"
    );
    assert!(
        message.contains("[redacted]"),
        "{prop}: credentials were not redacted: {message}"
    );
    assert!(
        !message.contains(KEY)
            && !message.contains("bkt1_")
            && !message.contains("TAILMARKER")
            && !message.contains("hidden-field-value"),
        "{prop}: secret or unbounded content leaked: {message}"
    );
    assert!(
        message.chars().count() < 400,
        "{prop}: refusal detail not bounded: {} chars",
        message.chars().count()
    );
    assert_eq!(mock.counts().creates, 0, "{prop}");
    let ledger = read_ledger(&sb2, "lab")?;
    assert_eq!(ledger["instances"], json!([]), "{prop}");
    assert_eq!(ledger["spent_micro"], 0, "{prop}");
    mock.assert_clean(prop);
    Ok(())
}

/// P-BB-25-7: ordered preset fallback skips stocked-out GPUs in exact order and
/// emits preset_fallback warnings; exhaustion fails loudly naming every preset
/// and voids the definitive-refusal reservation without local fallback.
#[test]
#[ignore = "cloud-mock"]
fn cloud_mock_25_7_ordered_preset_fallback_and_exhaustion() -> Result<()> {
    let prop = "P-BB-25-7";
    let bins = require_cloud_mock(prop);
    let mock = CloudMock::new(Api::Runpod, bins.clone(), false)?;
    let sb = new_cloud_home("t25-fallback", &bins, &mock)?;
    let _ = install_lab(&sb, Api::Runpod, &["--max-instances", "2"], prop);
    mock.stockout_gpu(
        GPU,
        400,
        "There are no longer any instances available with the requested specifications",
    );
    let args = farm_up_args("rtx5090,rtx4090,l40s", "1", "60s", &[]);
    let out = sb.ba(&args)?;
    assert!(
        out.stderr.contains("preset_fallback")
            && out.stderr.contains("from=rtx5090")
            && out.stderr.contains("to=rtx4090"),
        "{prop}: missing structured fallback warning: {}",
        out.stderr
    );
    let up_json = parse_ok(&out, prop);
    assert_eq!(up_json["created"], 1, "{prop}");
    assert_eq!(up_json["presets"], json!(["rtx4090"]), "{prop}");
    assert_eq!(
        mock.attempted_gpus(),
        vec![GPU.to_owned(), "NVIDIA GeForce RTX 4090".to_owned()],
        "{prop}: exact preset attempt order"
    );
    let st = farm_status(&sb, prop);
    assert_eq!(st["instances"][0]["preset"], "rtx4090", "{prop}");
    let down = farm_down(&sb);
    let down_json = parse_ok(&down, prop);
    assert_eq!(down_json["instances"], json!([]), "{prop}");
    let spent_after_first = down_json["spent_micro"].as_u64().expect("spent");
    assert!(spent_after_first > 0, "{prop}");
    assert_eq!(mock.machines_with_pods(), 0, "{prop}");
    assert!(
        no_use_locks(&sb),
        "{prop}: orphan .use lock after down: {:?}",
        use_lock_files(&sb)
    );

    mock.stockout_gpu("NVIDIA GeForce RTX 4090", 400, "out of stock in requested datacenter");
    mock.stockout_gpu("NVIDIA L40S", 503, "no available machines for L40S capacity");
    let before_attempts = mock.attempted_gpus().len();
    let out = sb.ba(&args)?;
    let err = err_envelope(&out, prop);
    out.assert_exit(prop, 2);
    let message = err["error"]["message"].as_str().unwrap_or("");
    assert!(
        message.contains("all requested presets exhausted for provider 'lab'"),
        "{prop}: expected loud exhaustion, got {message}"
    );
    for name in ["rtx5090", "rtx4090", "l40s"] {
        assert!(
            message.contains(name),
            "{prop}: exhaustion error omits preset {name}: {message}"
        );
    }
    assert!(
        message.contains("HTTP 400") && message.contains("HTTP 503"),
        "{prop}: exhaustion error omits exact HTTP errors: {message}"
    );
    let attempts = mock.attempted_gpus()[before_attempts..].to_vec();
    assert_eq!(
        attempts,
        vec![
            GPU.to_owned(),
            "NVIDIA GeForce RTX 4090".to_owned(),
            "NVIDIA L40S".to_owned(),
            "NVIDIA L40S".to_owned(),
            "NVIDIA L40S".to_owned(),
        ],
        "{prop}: ordered fallback attempt sequence"
    );
    let st = farm_status(&sb, prop);
    assert_eq!(st["instances"], json!([]), "{prop}");
    assert_eq!(st["spent_micro"], spent_after_first, "{prop}: refusal changed spend");
    assert_eq!(mock.machines_with_pods(), 0, "{prop}");
    assert!(
        no_use_locks(&sb),
        "{prop}: orphan .use lock after stockout exhaustion: {:?}",
        use_lock_files(&sb)
    );
    mock.assert_clean(prop);
    Ok(())
}

/// P-BB-25-7 / P-BB-25-8: definitive refusals void the reservation in one
/// attempt, transient capacity refusals retry, and ambiguous/unconfirmed
/// creates leave a retiring reservation that reconcile settles without a
/// duplicate create.
#[test]
#[ignore = "cloud-mock"]
fn cloud_mock_25_7_refusal_classification_and_ambiguous_503() -> Result<()> {
    let prop = "P-BB-25-7";
    let bins = require_cloud_mock(prop);

    #[derive(Clone, Copy)]
    enum Expect {
        Transient,
        Definitive,
        Ambiguous,
    }
    let run_case = |label: &str, code: u16, detail: &str, expect: Expect| -> Result<()> {
        let mock = CloudMock::new(Api::Runpod, bins.clone(), false)?;
        let sb = new_cloud_home(&format!("t25-refuse-{label}"), &bins, &mock)?;
        let _ = install_lab(&sb, Api::Runpod, &["--max-instances", "1"], prop);
        mock.create_status(code, detail);
        let args = farm_up_args("rtx5090", "1", "60s", &[]);
        let out = sb.ba(&args)?;
        let err = err_envelope(&out, prop);
        out.assert_exit(prop, 2);
        let message = err["error"]["message"].as_str().unwrap_or("");
        match expect {
            Expect::Transient => {
                assert!(
                    message.contains(&format!("provider refused create (HTTP {code})")),
                    "{prop} {label}: {message}"
                );
                assert_eq!(
                    mock.attempted_gpus().len(),
                    3,
                    "{prop} {label}: expected 3 capacity attempts"
                );
                let ledger = read_ledger(&sb, "lab")?;
                assert_eq!(ledger["instances"], json!([]), "{prop} {label}");
                assert_eq!(ledger["spent_micro"], 0, "{prop} {label}");
                assert!(
                    no_use_locks(&sb),
                    "{prop} {label}: .use lock left after transient refusal: {:?}",
                    use_lock_files(&sb)
                );
            }
            Expect::Definitive => {
                assert!(
                    message.contains(&format!("provider refused create (HTTP {code})")),
                    "{prop} {label}: {message}"
                );
                assert!(
                    !message.contains("bkt1_") && !message.contains(KEY),
                    "{prop} {label}: secret leaked: {message}"
                );
                assert_eq!(
                    mock.attempted_gpus().len(),
                    1,
                    "{prop} {label}: definitive refusal retried"
                );
                let ledger = read_ledger(&sb, "lab")?;
                assert_eq!(ledger["instances"], json!([]), "{prop} {label}");
                assert_eq!(ledger["spent_micro"], 0, "{prop} {label}");
                assert!(
                    no_use_locks(&sb),
                    "{prop} {label}: .use lock left after definitive refusal: {:?}",
                    use_lock_files(&sb)
                );
            }
            Expect::Ambiguous => {
                assert!(
                    message.contains("reserved for reconciliation"),
                    "{prop} {label}: expected unconfirmed liability, got {message}"
                );
                assert_eq!(
                    mock.attempted_gpus().len(),
                    1,
                    "{prop} {label}: ambiguous create retried"
                );
                let st = farm_status(&sb, prop);
                let rows = st["instances"].as_array().expect("instances");
                assert_eq!(rows.len(), 1, "{prop} {label}");
                assert!(rows[0]["id"].is_null(), "{prop} {label}");
                assert_eq!(rows[0]["retiring"], true, "{prop} {label}");
                assert_eq!(rows[0]["reserved_micro"], BUDGET, "{prop} {label}");
                let rec = farm_reconcile(&sb);
                let rec_json = parse_ok(&rec, prop);
                assert_eq!(rec_json["instances"], json!([]), "{prop} {label}");
                let spent = rec_json["spent_micro"].as_u64().expect("spent");
                assert!(spent >= BUDGET, "{prop} {label}: spent {spent} < reserved");
                assert_eq!(
                    mock.attempted_gpus().len(),
                    1,
                    "{prop} {label}: reconcile recreated"
                );
                assert_eq!(mock.machines_with_pods(), 0, "{prop} {label}");
                assert!(no_use_locks(&sb), "{prop} {label}: .use lock left");
            }
        }
        mock.assert_clean(prop);
        Ok(())
    };

    run_case("capacity-400", 400, "no available machines", Expect::Transient)?;
    run_case("capacity-503", 503, "out of stock capacity", Expect::Transient)?;
    run_case(
        "billing-400",
        400,
        "billing balance insufficient with no available capacity",
        Expect::Definitive,
    )?;
    run_case("forbidden-403", 403, "forbidden", Expect::Definitive)?;
    run_case("missing-404", 404, "not found", Expect::Definitive)?;
    run_case("conflict-409", 409, "already exists", Expect::Definitive)?;
    run_case("invalid-422", 422, "invalid image tag", Expect::Definitive)?;
    run_case("redacted-422", 422, "rejected {token} token", Expect::Definitive)?;
    run_case("timeout-408", 408, "request timeout", Expect::Ambiguous)?;
    run_case("server-500", 500, "internal error", Expect::Ambiguous)?;
    run_case("generic-503", 503, "Service Unavailable", Expect::Ambiguous)?;
    Ok(())
}

/// P-BB-25-8: a committed create whose HTTP reply is lost leaves a retiring
/// reservation with no duplicate POST; explicit reconcile after publish
/// recovers the pod, terminates it, settles spent >= reservation and clears
/// locks and processes.
#[test]
#[ignore = "cloud-mock"]
fn cloud_mock_25_8_lost_response_and_reconcile() -> Result<()> {
    let prop = "P-BB-25-8";
    let bins = require_cloud_mock(prop);
    let mock = CloudMock::new(Api::Runpod, bins.clone(), false)?;
    let sb = new_cloud_home("t25-lost", &bins, &mock)?;
    let _ = install_lab(&sb, Api::Runpod, &["--max-instances", "2"], prop);
    mock.lose_response();
    let args = farm_up_args("rtx5090", "1", "300s", &[]);
    let out = sb.ba(&args)?;
    let err = err_envelope(&out, prop);
    out.assert_exit(prop, 2);
    assert!(
        err["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("reserved for reconciliation")),
        "{prop}: expected unconfirmed create, got {err}"
    );
    assert_eq!(mock.counts().creates, 1, "{prop}: committed create");
    assert_eq!(mock.machines_with_pods(), 1, "{prop}: hidden pod should still run");
    let st = farm_status(&sb, prop);
    let rows = st["instances"].as_array().expect("instances");
    assert_eq!(rows.len(), 1, "{prop}");
    assert!(rows[0]["id"].is_null(), "{prop}");
    assert_eq!(rows[0]["retiring"], true, "{prop}");
    assert_eq!(rows[0]["reserved_micro"], BUDGET, "{prop}");

    // A second up must not issue another POST create.
    let out2 = sb.ba(&args)?;
    let err2 = err_envelope(&out2, prop);
    assert!(
        err2["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("unacknowledged create")),
        "{prop}: second up must fail on the unacknowledged liability, got {err2}"
    );
    assert_eq!(mock.counts().creates, 1, "{prop}: duplicate POST create issued");
    assert_eq!(mock.attempted_gpus().len(), 1, "{prop}");

    // Once the provider publishes the pod, reconcile recovers and destroys it.
    mock.publish();
    let rec = farm_reconcile(&sb);
    assert_redacted(&rec, prop);
    let rec_json = parse_ok(&rec, prop);
    assert_eq!(rec_json["instances"], json!([]), "{prop}");
    let spent = rec_json["spent_micro"].as_u64().expect("spent");
    assert!(spent >= BUDGET, "{prop}: ambiguous create settled below reservation");
    let counts = mock.counts();
    assert_eq!(counts.creates, 1, "{prop}");
    assert_eq!(counts.deletes, 1, "{prop}");
    assert!(counts.confirmed >= 1, "{prop}");
    assert_eq!(mock.machines_with_pods(), 0, "{prop}");
    assert!(mock.all_recorded_pids_dead(), "{prop}: pod worker still alive");
    let ledger = read_ledger(&sb, "lab")?;
    assert_eq!(ledger["instances"], json!([]), "{prop}");
    assert_eq!(ledger["spent_micro"], spent, "{prop}");
    assert!(no_use_locks(&sb), "{prop}: orphan .use lock left");
    mock.assert_clean(prop);
    Ok(())
}

/// P-BB-25-8: explicit down refuses to free capacity on a 409 termination
/// conflict or a queued 202 delete, retains the retiring reservation and later
/// reconcile confirms termination with zero pods and settled spend.
#[test]
#[ignore = "cloud-mock"]
fn cloud_mock_25_8_conflict_and_delayed_delete_cleanup() -> Result<()> {
    let prop = "P-BB-25-8";
    let bins = require_cloud_mock(prop);
    let mock = CloudMock::new(Api::Runpod, bins.clone(), false)?;
    let sb = new_cloud_home("t25-conflict", &bins, &mock)?;
    let _ = install_lab(&sb, Api::Runpod, &["--max-instances", "2"], prop);
    let args = farm_up_args("rtx5090", "1", "300s", &[]);
    let up = sb.ba(&args)?;
    assert_eq!(parse_ok(&up, prop)["created"], 1, "{prop}");
    assert_eq!(mock.machines_with_pods(), 1, "{prop}");

    mock.conflict(true);
    let down = farm_down(&sb);
    let err = err_envelope(&down, prop);
    assert!(
        err["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("cloud termination still pending")),
        "{prop}: 409 must retain liability, got {err}"
    );
    assert!(mock.counts().conflicts > 0, "{prop}");
    assert_eq!(mock.counts().deletes, 0, "{prop}");
    assert_eq!(mock.machines_with_pods(), 1, "{prop}");
    let st = farm_status(&sb, prop);
    assert_eq!(st["instances"][0]["retiring"], true, "{prop}");
    assert_eq!(st["instances"][0]["reserved_micro"], BUDGET, "{prop}");
    assert_eq!(st["spent_micro"], 0, "{prop}");
    mock.conflict(false);
    let rec = farm_reconcile(&sb);
    let rec_json = parse_ok(&rec, prop);
    assert_eq!(rec_json["instances"], json!([]), "{prop}");
    let spent_after_conflict = rec_json["spent_micro"].as_u64().expect("spent");
    assert!(spent_after_conflict > 0, "{prop}");
    assert_eq!(mock.counts().deletes, 1, "{prop}");
    assert_eq!(mock.machines_with_pods(), 0, "{prop}");

    // Delayed delete: DELETE returns 202 while list still shows the live pod.
    let up2 = sb.ba(&args)?;
    assert_eq!(parse_ok(&up2, prop)["created"], 1, "{prop}");
    assert_eq!(mock.machines_with_pods(), 1, "{prop}");
    mock.delay_delete();
    let down2 = farm_down(&sb);
    let err = err_envelope(&down2, prop);
    assert!(
        err["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("cloud termination still pending")),
        "{prop}: queued DELETE must retain liability, got {err}"
    );
    let counts = mock.counts();
    assert_eq!(counts.accepted, 1, "{prop}");
    assert_eq!(counts.deletes, 1, "{prop}");
    assert!(counts.lists >= 2, "{prop}");
    assert_eq!(mock.machines_with_pods(), 1, "{prop}");
    let st = farm_status(&sb, prop);
    assert_eq!(st["instances"][0]["retiring"], true, "{prop}");
    assert_eq!(st["instances"][0]["reserved_micro"], BUDGET, "{prop}");
    mock.missing_detail(false);
    let rec2 = farm_reconcile(&sb);
    let rec2_json = parse_ok(&rec2, prop);
    assert_eq!(rec2_json["instances"], json!([]), "{prop}");
    let spent_after_delay = rec2_json["spent_micro"].as_u64().expect("spent");
    assert!(spent_after_delay > spent_after_conflict, "{prop}");
    assert_eq!(mock.counts().deletes, 2, "{prop}");
    assert_eq!(mock.machines_with_pods(), 0, "{prop}");
    assert!(mock.all_recorded_pids_dead(), "{prop}: worker still alive");
    assert!(no_use_locks(&sb), "{prop}: orphan .use locks");
    mock.assert_clean(prop);
    Ok(())
}

/// P-BB-25-4 / P-BB-25-9: admission caps are enforced before any HTTP call,
/// invalid funding caps are refused, finite lifetime reserves exactly, and an
/// idle pod (idle_shutdown_s=1) is reaped automatically to zero pods.
#[test]
#[ignore = "cloud-mock"]
fn cloud_mock_25_9_budget_caps_and_idle_teardown() -> Result<()> {
    let prop = "P-BB-25-9";
    let bins = require_cloud_mock(prop);
    let mock = CloudMock::new(Api::Runpod, bins.clone(), false)?;
    let sb = new_cloud_home("t25-idle", &bins, &mock)?;
    let _ = install_lab(
        &sb,
        Api::Runpod,
        &[
            "--max-instances",
            "2",
            "--max-usd-per-hour",
            "5",
            "--max-total-usd",
            "10",
        ],
        prop,
    );
    let before = fs::read(ledger_path(&sb, "lab"))?;
    let dry = sb.ba(&farm_up_args("rtx5090", "2", "600s", &["--dry-run"]))?;
    let dry_json = parse_ok(&dry, prop);
    assert_eq!(dry_json["new"], 2, "{prop}");
    assert_eq!(dry_json["reservation"]["unit_micro"], BUDGET, "{prop}");
    assert_eq!(dry_json["reservation"]["additional_micro"], BUDGET * 2, "{prop}");
    assert_eq!(dry_json["reservation"]["total_micro"], BUDGET * 2, "{prop}");
    assert_eq!(dry_json["reservation"]["hourly_micro"], 5_000_000, "{prop}");
    let over = sb.ba(&farm_up_args("rtx5090", "3", "600s", &["--dry-run"]))?;
    let err = err_envelope(&over, prop);
    assert!(
        err["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("cloud instance limit exceeded")),
        "{prop}: {err}"
    );
    let tiny = sb.ba(&farm_up_args(
        "rtx5090",
        "1",
        "600s",
        &["--max-usd", "0.01", "--dry-run"],
    ))?;
    let err = err_envelope(&tiny, prop);
    assert!(
        err["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("cloud reservation exceeds --max-usd")),
        "{prop}: {err}"
    );
    let cap_args = farm_up_args("rtx5090", "2", "600s", &["--max-usd", "5.0", "--dry-run"]);
    let cap = sb.ba(&cap_args)?;
    let err = err_envelope(&cap, prop);
    assert!(
        err["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("cloud reservation exceeds --max-usd")),
        "{prop}: {err}"
    );
    assert_eq!(mock.counts().requests, 0, "{prop}: rejected admission hit HTTP");
    assert_eq!(fs::read(ledger_path(&sb, "lab"))?, before, "{prop}");
    assert!(
        !sb.config_home.join("baku/workers.json").exists(),
        "{prop}: rejected admission started broker"
    );

    // Funding cap exceeding max_total_usd is refused without modifying config.
    let provider_file = sb.config_home.join("baku/farm/providers/lab.json");
    let provider_before = fs::read(&provider_file)?;
    let custom_path = sb.write_file("custom-provider.json", CUSTOM_CONFIG)?;
    let custom_s = custom_path.to_string_lossy().into_owned();
    let bad_cap = sb.ba(&[
        "--session",
        "film",
        "farm",
        "provider",
        "add",
        "lab",
        "--file",
        &custom_s,
        "--origin",
        "https://gateway.example.com",
        "--api-key-env",
        KEY_ENV,
        "--image",
        IMAGE,
        "--max-total-usd",
        "5",
        "--funding-cap-usd",
        "6",
    ]);
    let bad_cap = bad_cap?;
    let err = err_envelope(&bad_cap, prop);
    assert!(
        err["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("must not exceed max_total_usd")),
        "{prop}: expected funding cap refusal, got {err}"
    );
    assert_eq!(fs::read(&provider_file)?, provider_before, "{prop}: bad cap rewrote config");

    // Finite lifetime reserves exactly charge(rate, max_lifetime_s).
    let _ = install_lab(
        &sb,
        Api::Runpod,
        &[
            "--max-instances",
            "2",
            "--max-usd-per-hour",
            "5",
            "--max-total-usd",
            "10",
            "--idle-shutdown-s",
            "30",
            "--max-lifetime-s",
            "60",
        ],
        prop,
    );
    let ledger_before_finite = fs::read(ledger_path(&sb, "lab"))?;
    let finite = sb.ba(&farm_up_args("rtx5090", "2", "30s", &["--dry-run"]))?;
    let finite_json = parse_ok(&finite, prop);
    assert_eq!(finite_json["max_lifetime_s"], 60, "{prop}");
    assert_eq!(finite_json["reservation"]["unit_micro"], 125_000, "{prop}");
    assert_eq!(finite_json["reservation"]["additional_micro"], 250_000, "{prop}");
    assert_eq!(finite_json["reservation"]["total_micro"], 250_000, "{prop}");
    assert_eq!(fs::read(ledger_path(&sb, "lab"))?, ledger_before_finite, "{prop}");
    assert_eq!(mock.counts().requests, 0, "{prop}: finite dry-run hit HTTP");

    // Idle teardown: idle_shutdown_s=1 reaps the pod and settles the ledger.
    let _ = install_lab(
        &sb,
        Api::Runpod,
        &[
            "--max-instances",
            "2",
            "--max-usd-per-hour",
            "5",
            "--max-total-usd",
            "10",
            "--idle-shutdown-s",
            "1",
        ],
        prop,
    );
    let up = sb.ba(&[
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
    ])?;
    let up_json = parse_ok(&up, prop);
    assert_eq!(up_json["created"], 1, "{prop}");
    assert_eq!(mock.machines_with_pods(), 1, "{prop}");
    wait_until(
        Duration::from_secs(20),
        Duration::from_millis(150),
        "idle pod teardown to zero pods and empty ledger",
        || {
            let counts = mock.counts();
            if counts.deletes < 1 || counts.confirmed < 1 || counts.creates != 1 {
                return false;
            }
            if mock.machines_with_pods() != 0 || !mock.all_recorded_pids_dead() {
                return false;
            }
            read_ledger(&sb, "lab").is_ok_and(|ledger| {
                ledger["instances"] == json!([])
                    && ledger["spent_micro"].as_u64().is_some_and(|s| s > 0)
            })
        },
    )?;
    let st = farm_status(&sb, prop);
    assert_eq!(st["instances"], json!([]), "{prop}");
    assert!(
        st["spent_micro"].as_u64().is_some_and(|s| s > 0),
        "{prop}: idle teardown did not settle spend"
    );
    let counts = mock.counts();
    assert_eq!(counts.creates, 1, "{prop}");
    assert_eq!(counts.deletes, 1, "{prop}");
    assert!(counts.confirmed >= 1, "{prop}");
    assert_eq!(mock.machines_with_pods(), 0, "{prop}");
    assert!(mock.all_recorded_pids_dead(), "{prop}: idle worker still alive");
    assert!(no_use_locks(&sb), "{prop}: orphan .use lock after idle teardown");
    mock.assert_clean(prop);
    Ok(())
}

/// P-BB-25-10: end-to-end --cloud-only render.sequence with a real spawned
/// loopback worker renders every requested frame with exact geometry and leaves
/// zero pods, zero worker processes and an empty settled ledger.
#[test]
#[ignore = "cloud-mock"]
fn cloud_mock_25_10_cloud_only_render_sequence_zero_pods() -> Result<()> {
    let prop = "P-BB-25-10";
    let bins = require_cloud_mock(prop);
    let mock = CloudMock::new(Api::Runpod, bins.clone(), false)?;
    let sb = new_cloud_home("t25-render", &bins, &mock)?;
    let _ = install_lab(&sb, Api::Runpod, &["--max-instances", "1"], prop);
    let script = sb.write_file("scene.blood", SCENE_BLOOD)?;
    let run_scene = sb.run_blood_file("film", &script, &["--no-qa"])?;
    assert!(
        run_scene.success(),
        "{prop}: scene build failed: {}",
        run_scene.summary()
    );
    let out_dir = sb.work_dir.join("cloud-frames");
    let out_dir_s = out_dir.to_string_lossy().into_owned();
    let render = sb.ba_session(
        "film",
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
            &out_dir_s,
        ],
    )?;
    assert_redacted(&render, prop);
    let render_json = parse_ok(&render, prop);
    assert_eq!(render_json["frames_rendered"], 2, "{prop}: {render_json}");
    for frame in [1u32, 2] {
        let path = out_dir.join(format!("frame_{frame:04}.png"));
        let img = read_image(&path)?;
        assert_eq!((img.width, img.height), (64, 36), "{prop}: frame {frame}");
        assert!(img.mean_luma > 0.0, "{prop}: frame {frame} blank");
        assert!(
            img.non_black_frac > 0.0,
            "{prop}: frame {frame} all black"
        );
    }
    // A one-shot render.sequence without --keep-warm retires its leased pod on
    // lease drop, leaving zero pods before any explicit farm down.
    assert_eq!(mock.counts().creates, 1, "{prop}");
    assert_eq!(mock.counts().deletes, 1, "{prop}");
    assert_eq!(mock.machines_with_pods(), 0, "{prop}");
    assert!(mock.all_recorded_pids_dead(), "{prop}: worker still alive");
    assert!(
        no_use_locks(&sb),
        "{prop}: leftover .use lock files after render before farm down: {:?}",
        use_lock_files(&sb)
    );
    let ledger = read_ledger(&sb, "lab")?;
    assert_eq!(ledger["instances"], json!([]), "{prop}");
    let down = farm_down(&sb);
    let down_json = parse_ok(&down, prop);
    assert_eq!(down_json["instances"], json!([]), "{prop}");
    assert!(
        down_json["spent_micro"].as_u64().is_some_and(|s| s > 0),
        "{prop}"
    );
    assert_eq!(mock.counts().deletes, 1, "{prop}");
    assert_eq!(mock.machines_with_pods(), 0, "{prop}");
    assert!(mock.all_recorded_pids_dead(), "{prop}: worker still alive");
    assert!(no_use_locks(&sb), "{prop}: orphan .use lock");
    mock.assert_clean(prop);
    sb.shutdown_session("film");
    Ok(())
}

/// P-BB-25-7: shrinkable property over refusal status/detail pairs verifying
/// the independent transient-capacity classifier matches retry counts, error
/// envelopes, liability retention and reconcile settlement.
#[test]
#[ignore = "cloud-mock"]
fn cloud_mock_25_7_pbt_refusal_classification() {
    let prop = "P-BB-25-7";
    let bins = require_cloud_mock(prop);
    let details = [
        "no available machines",
        "out of stock",
        "insufficient credit balance with capacity",
        "no instances available in EU-RO-1",
        "billing balance low; no available instances",
        "invalid image: bad tag",
        "forbidden for this account",
        "Service Unavailable",
        "funding source unavailable",
    ];
    bb_property(
        prop,
        5,
        gens::tuple((
            gens::constant_from(vec![400u16, 403, 404, 409, 422, 429, 503]),
            gens::constant_from(details.to_vec()),
        )),
        |_cx, (code, detail)| {
            let transient = classify_transient(code, detail);
            let definitive = matches!(code, 400 | 403 | 404 | 409 | 422) && !transient;
            let mock = CloudMock::new(Api::Runpod, bins.clone(), false).expect("mock");
            let sb = new_cloud_home("pbt-refusal", &bins, &mock).expect("sandbox");
            let _ = install_lab(&sb, Api::Runpod, &["--max-instances", "1"], prop);
            mock.create_status(code, detail);
            let args = farm_up_args("rtx5090", "1", "60s", &[]);
            let out = sb.ba(&args).expect("farm up");
            if transient {
                let err = err_envelope(&out, prop);
                prop_assert_eq!(out.code, Some(2), "P-BB-25-7");
                prop_assert!(
                    err["error"]["message"]
                        .as_str()
                        .is_some_and(|m| m.contains(&format!("provider refused create (HTTP {code})"))),
                    "P-BB-25-7: transient details {detail} ({code}) -> {err}"
                );
                prop_assert_eq!(mock.attempted_gpus().len(), 3, "P-BB-25-7");
                let ledger = read_ledger(&sb, "lab").expect("ledger");
                prop_assert_eq!(ledger["instances"], json!([]), "P-BB-25-7");
                prop_assert_eq!(ledger["spent_micro"], 0, "P-BB-25-7");
                prop_assert!(
                    no_use_locks(&sb),
                    "P-BB-25-7: .use lock left after transient refusal: {:?}",
                    use_lock_files(&sb)
                );
            } else if definitive {
                let err = err_envelope(&out, prop);
                prop_assert_eq!(out.code, Some(2), "P-BB-25-7");
                prop_assert!(
                    err["error"]["message"]
                        .as_str()
                        .is_some_and(|m| m.contains(&format!("provider refused create (HTTP {code})"))),
                    "P-BB-25-7: definitive details {detail} ({code}) -> {err}"
                );
                prop_assert_eq!(mock.attempted_gpus().len(), 1, "P-BB-25-7");
                let ledger = read_ledger(&sb, "lab").expect("ledger");
                prop_assert_eq!(ledger["instances"], json!([]), "P-BB-25-7");
                prop_assert_eq!(ledger["spent_micro"], 0, "P-BB-25-7");
                prop_assert!(
                    no_use_locks(&sb),
                    "P-BB-25-7: .use lock left after definitive refusal: {:?}",
                    use_lock_files(&sb)
                );
            } else {
                let err = err_envelope(&out, prop);
                prop_assert_eq!(out.code, Some(2), "P-BB-25-7");
                prop_assert!(
                    err["error"]["message"]
                        .as_str()
                        .is_some_and(|m| m.contains("reserved for reconciliation")),
                    "P-BB-25-7: ambiguous details {detail} ({code}) -> {err}"
                );
                prop_assert_eq!(mock.attempted_gpus().len(), 1, "P-BB-25-7");
                let rec = farm_reconcile(&sb);
                let rec_json = parse_ok(&rec, prop);
                prop_assert_eq!(rec_json["instances"], json!([]), "P-BB-25-7");
                prop_assert!(
                    rec_json["spent_micro"].as_u64().is_some_and(|s| s >= BUDGET),
                    "P-BB-25-7: ambiguous liability settled below reservation"
                );
                prop_assert!(
                    no_use_locks(&sb),
                    "P-BB-25-7: .use lock left after reconcile: {:?}",
                    use_lock_files(&sb)
                );
            }
            mock.assert_clean(prop);
        },
    )
    .check();
}

/// P-BB-25-11: GPU OPTIX cloud lane renders a tiny frame through a real
/// loopback pod with device=OPTIX policy and tears down to zero pods.
#[test]
#[ignore = "gpu"]
fn gpu_cloud_mock_p_bb_25_11_optix_cloud_render() -> Result<()> {
    let prop = "P-BB-25-11";
    require_gpu(prop);
    let bins = require_cloud_mock(prop);
    let mock = CloudMock::new(Api::Runpod, bins.clone(), true)?;
    let mut sb = Sandbox::with_opts(
        "t25-optix",
        SandboxOpts {
            bins: Some(bins.clone()),
            gpu: true,
            extra_env: vec![
                ("BAKU_FARM_MOCK_HTTP".to_owned(), mock.host_port()),
                (KEY_ENV.to_owned(), KEY.to_owned()),
            ],
            timeout: Some(Duration::from_secs(120)),
            ..SandboxOpts::default()
        },
    )?;
    sb.write_farm_policy(&json!({"loopback": true, "device": "OPTIX"}))?;
    let studio = sb.root.join("studio");
    fs::create_dir_all(&studio)?;
    sb.extra_env.push((
        "BAKU_FARM_ASSET_ROOT".to_owned(),
        studio.to_string_lossy().into_owned(),
    ));
    let _ = install_lab(&sb, Api::Runpod, &["--max-instances", "1"], prop);
    let script = sb.write_file("scene.blood", SCENE_BLOOD)?;
    let run_scene = sb.run_blood_file("film", &script, &["--no-qa"])?;
    assert!(
        run_scene.success(),
        "{prop}: scene build failed: {}",
        run_scene.summary()
    );
    let out_dir = sb.work_dir.join("optix-frames");
    let out_dir_s = out_dir.to_string_lossy().into_owned();
    let render = sb.ba_session(
        "film",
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
            "1",
            "--samples",
            "1",
            "--out_dir",
            &out_dir_s,
        ],
    )?;
    let render_json = parse_ok(&render, prop);
    assert_eq!(render_json["frames_rendered"], 1, "{prop}: {render_json}");
    let img = read_image(&out_dir.join("frame_0001.png"))?;
    assert_eq!((img.width, img.height), (64, 36), "{prop}");
    assert!(img.mean_luma > 0.0, "{prop}: frame blank");
    let down = farm_down(&sb);
    let down_json = parse_ok(&down, prop);
    assert_eq!(down_json["instances"], json!([]), "{prop}");
    assert_eq!(mock.machines_with_pods(), 0, "{prop}");
    assert!(mock.all_recorded_pids_dead(), "{prop}");
    assert!(
        no_use_locks(&sb),
        "{prop}: orphan .use lock after down: {:?}",
        use_lock_files(&sb)
    );
    mock.assert_clean(prop);
    sb.shutdown_session("film");
    Ok(())
}
