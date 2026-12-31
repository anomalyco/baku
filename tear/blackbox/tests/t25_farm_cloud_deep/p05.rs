//! T25-deep p05: SSRF origin matrix/proxy isolation, credential non-leakage,
//! redirect/oversize/echo HTTP boundaries, and paired-Home catalog secrecy.

use crate::farm_deep_common::cloud_mock::*;
use crate::farm_deep_common::*;
use anyhow::Result;
use ba_tear_bb::oracles::{read_blend, read_image};
use ba_tear_bb::{
    CmdOut, FarmNode, HttpAction, HttpRequest, HttpResponse, MockHttpServer, Sandbox, SandboxOpts,
    bb_property, binary_supports_cloud_mock, require_blood, require_cloud_mock, require_cycles,
    wait_until,
};
use serde_json::{Value, json};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tear_pbt::prelude::*;

const SENTINEL_ENV: &str = "BAKU_SENTINEL_API_KEY";
const SENTINEL: &str = "sk-baku-sentinel-9f8e7d6c5b4a3210";
const RUNPOD_SENTINEL: &str = "runpod-sentinel-9a2b-cdef";
const PEER_KEY: &str = "baku-peer-sentinel-8c1d";
const GUARD_ENV: &str = "BAKU_GUARD_API_KEY";
const GUARD_SECRET: &str = "sk-baku-sentinel-meta-7f3a2c";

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

fn provider_file(sb: &Sandbox, name: &str) -> PathBuf {
    sb.config_home
        .join("baku")
        .join("farm")
        .join("providers")
        .join(format!("{name}.json"))
}

fn mode_of(path: &Path) -> u32 {
    fs::symlink_metadata(path)
        .unwrap_or_else(|e| panic!("stat {}: {e}", path.display()))
        .permissions()
        .mode()
        & 0o777
}

fn assert_mode(path: &Path, expected: u32, prop: &str) {
    let actual = mode_of(path);
    assert_eq!(
        actual,
        expected,
        "{prop}: {} mode is {actual:o}, expected {expected:o}",
        path.display()
    );
}

fn assert_output_clean(out: &CmdOut, secrets: &[&str], prop: &str) {
    for text in [&out.stdout, &out.stderr] {
        for secret in secrets {
            if !secret.is_empty() {
                assert!(
                    !text.contains(secret),
                    "{prop}: secret leaked in CLI output"
                );
            }
        }
    }
}

fn origin_config(sb: &Sandbox, rel: &str, origin: &str) -> Result<PathBuf> {
    let mut base: Value = serde_json::from_str(CUSTOM_CONFIG)?;
    base["adapter"]["origin"] = json!(origin);
    sb.write_file(rel, serde_json::to_vec(&base)?)
}

fn add_from_config(sb: &Sandbox, name: &str, file: &Path, origin: &str) -> Result<CmdOut> {
    let file_s = path_str(file);
    sb.ba(&[
        "--session",
        "film",
        "farm",
        "provider",
        "add",
        name,
        "--file",
        &file_s,
        "--origin",
        origin,
        "--api-key-env",
        KEY_ENV,
        "--image",
        IMAGE,
        "--funding-project",
        "isolated",
    ])
}

// ---------------------------------------------------------------------------
// P-BB-25D-05: stock SSRF origin matrix and proxy isolation
// ---------------------------------------------------------------------------

#[test]
fn p_bb_25d_05_stock_ssrf_origin_matrix_and_proxy_isolation() -> Result<()> {
    let prop = "P-BB-25D-05";
    let sb = Sandbox::new("t25d05-origin")?;
    let supports_mock = binary_supports_cloud_mock(&sb.bins);
    let trap = MockHttpServer::start(|_req| {
        HttpAction::Reply(HttpResponse::json(
            200,
            &json!({"detail": "trap must never be reached"}),
        ))
    })?;

    let bad_origins: Vec<String> = vec![
        "http://".into(),
        "http://api.good-provider.com".into(),
        "ftp://".into(),
        "ftp://api.good-provider.com".into(),
        "file://".into(),
        "file:///etc/passwd".into(),
        "ws://api.good-provider.com".into(),
        "127.0.0.1".into(),
        "https://127.0.0.1".into(),
        "127.0.0.2".into(),
        "https://127.0.0.2".into(),
        "[::1]".into(),
        "https://[::1]".into(),
        "https://[::ffff:127.0.0.1]".into(),
        "https://[::ffff:169.254.169.254]".into(),
        "10.0.0.1".into(),
        "https://10.0.0.1".into(),
        "172.16.0.1".into(),
        "https://172.16.0.1".into(),
        "172.31.255.254".into(),
        "https://172.31.255.254".into(),
        "192.168.1.1".into(),
        "https://192.168.1.1".into(),
        "169.254.169.254".into(),
        "https://169.254.169.254".into(),
        "100.64.0.1".into(),
        "https://100.64.0.1".into(),
        "0.0.0.0".into(),
        "https://0.0.0.0".into(),
        "2130706433".into(),
        "https://2130706433".into(),
        "0x7f000001".into(),
        "https://0x7f000001".into(),
        "localhost".into(),
        "https://localhost".into(),
        "foo.localhost".into(),
        "https://foo.localhost".into(),
        "foo.local".into(),
        "https://foo.local".into(),
        "foo.internal".into(),
        "https://foo.internal".into(),
        "foo.lan".into(),
        "https://foo.lan".into(),
        "https://user:pass@api.example.com".into(),
        "https://api.example.com/path".into(),
        "https://api.example.com?q=1".into(),
        "https://api.example.com#frag".into(),
        "https://api.good-provider.com\r\nX-Injected: 1".into(),
    ];
    for (idx, origin) in bad_origins.iter().enumerate() {
        let file = origin_config(&sb, &format!("bad-origin-{idx}.json"), origin)?;
        let out = add_from_config(&sb, "bad", &file, origin)?;
        let err = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
        assert!(
            err["error"]["message"]
                .as_str()
                .is_some_and(|m| m.contains("expected a public HTTPS provider origin")),
            "{prop}: origin {origin:?} accepted or wrong error: {err}"
        );
        assert!(
            !provider_file(&sb, "bad").exists(),
            "{prop}: rejected origin installed: {origin:?}"
        );
    }
    let list = ok_json(
        &sb.ba(&["--session", "film", "farm", "provider", "list"])?,
        prop,
    );
    assert_eq!(
        list["installed"],
        json!([]),
        "{prop}: rejected origins installed"
    );
    assert_eq!(
        trap.request_count(),
        0,
        "{prop}: rejected origins reached the trap server"
    );

    // Positive controls: a bare public HTTPS origin and explicit :443 install.
    for (name, origin) in [
        ("good-a", "https://api.good-provider.com"),
        ("good-b", "https://api.good-provider.com:443"),
    ] {
        let file = origin_config(&sb, &format!("{name}.json"), origin)?;
        let out = add_from_config(&sb, name, &file, origin)?;
        assert_eq!(ok_json(&out, prop), json!({"installed": name}));
        assert_output_clean(&out, &[KEY], prop);
        let saved = read_json(&provider_file(&sb, name));
        assert_eq!(saved["config"]["adapter"]["origin"], origin, "{prop}");
        assert_eq!(saved["project"], "isolated", "{prop}");
        assert_mode(&provider_file(&sb, name), 0o600, prop);
        let show = ok_json(
            &sb.ba(&[
                "--session",
                "film",
                "farm",
                "provider",
                "show",
                name,
            ])?,
            prop,
        );
        assert_eq!(show["origin"], origin, "{prop}");
    }
    assert_eq!(trap.request_count(), 0, "{prop}: positive add hit trap");

    // Install a custom provider whose documentation origin resolves nowhere,
    // then prove proxy env vars never reroute the credential-bearing request.
    let lab_cfg = sb.write_file("lab.json", CUSTOM_CONFIG)?;
    let lab_cfg_s = path_str(&lab_cfg);
    let add = sb.ba(&[
        "--session",
        "film",
        "farm",
        "provider",
        "add",
        "lab",
        "--file",
        &lab_cfg_s,
        "--origin",
        "https://gateway.example.com",
        "--api-key-env",
        KEY_ENV,
        "--image",
        IMAGE,
        "--funding-project",
        "isolated",
    ])?;
    assert_eq!(ok_json(&add, prop), json!({"installed": "lab"}));
    let lab_file = provider_file(&sb, "lab");
    let wrapper = read_json(&lab_file);
    assert_eq!(
        wrapper["config"]["adapter"]["origin"],
        "https://gateway.example.com",
        "{prop}"
    );
    assert_eq!(wrapper["project"], "isolated", "{prop}");
    assert_mode(&lab_file, 0o600, prop);

    let trap_url = trap.url();
    let trap_host = trap.host_port();
    let up_args = [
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
    ];
    let mut proxy_env: Vec<(&str, Option<&str>)> = vec![
        ("HTTP_PROXY", Some(trap_url.as_str())),
        ("HTTPS_PROXY", Some(trap_url.as_str())),
        ("ALL_PROXY", Some(trap_url.as_str())),
        ("http_proxy", Some(trap_url.as_str())),
        ("https_proxy", Some(trap_url.as_str())),
        (KEY_ENV, Some(KEY)),
    ];
    let out = sb.ba_env(&up_args, &proxy_env)?;
    let err = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
    assert!(
        err["error"]["message"]
            .as_str()
            .is_some_and(|m| !m.is_empty()),
        "{prop}: missing error message: {err}"
    );
    assert_output_clean(&out, &[KEY], prop);
    assert_eq!(
        trap.request_count(),
        0,
        "{prop}: proxy environment redirected provider HTTP to trap"
    );
    let ledger = read_ledger(&sb, "lab")?;
    assert_eq!(ledger["instances"], json!([]), "{prop}");
    assert_eq!(ledger["spent_micro"], 0, "{prop}");
    let status = ok_json(
        &sb.ba(&[
            "--session",
            "film",
            "farm",
            "status",
            "--provider",
            "lab",
        ])?,
        prop,
    );
    assert_eq!(status["instances"], json!([]), "{prop}");

    if supports_mock {
        eprintln!(
            "[skip] {prop}: cloud-mock binary honors BAKU_FARM_MOCK_HTTP; skipping stock-ignore sub-check"
        );
    } else {
        proxy_env.push(("BAKU_FARM_MOCK_HTTP", Some(trap_host.as_str())));
        let out = sb.ba_env(&up_args, &proxy_env)?;
        let err = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
        assert!(
            err["error"]["message"]
                .as_str()
                .is_some_and(|m| !m.is_empty()),
            "{prop}: missing stock mock-ignore error: {err}"
        );
        assert_output_clean(&out, &[KEY], prop);
        assert_eq!(
            trap.request_count(),
            0,
            "{prop}: stock release must ignore BAKU_FARM_MOCK_HTTP"
        );
        let ledger = read_ledger(&sb, "lab")?;
        assert_eq!(ledger["instances"], json!([]), "{prop}");
        assert_eq!(ledger["spent_micro"], 0, "{prop}");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// P-BB-25D-05: shrinkable SSRF origin mutation property
// ---------------------------------------------------------------------------

#[test]
fn p_bb_25d_05_pbt_ssrf_origin_mutations() {
    let prop = "P-BB-25D-05";
    let schemes = [
        "https://",
        "http://",
        "ftp://",
        "file://",
        "HTTPS://",
        "https:/",
        "ws://",
        "",
    ];
    let hosts = [
        "api.good-provider.com",
        "127.0.0.1",
        "127.0.0.2",
        "127.1",
        "0x7f000001",
        "2130706433",
        "0177.0.0.1",
        "0.0.0.0",
        "0.0.0.1",
        "10.0.0.1",
        "10.255.255.255",
        "172.16.0.1",
        "172.31.255.254",
        "192.168.1.1",
        "192.168.255.255",
        "169.254.169.254",
        "169.254.0.1",
        "100.64.0.1",
        "100.127.255.254",
        "[::1]",
        "[::]",
        "[fc00::1]",
        "[fd00::1]",
        "[fe80::1]",
        "[::ffff:127.0.0.1]",
        "[::ffff:169.254.169.254]",
        "localhost",
        "x.localhost",
        "x.local",
        "x.internal",
        "x.lan",
        "x.home.arpa",
        "x.invalid",
        "x.test",
        "x.onion",
        "user:pass@api.good-provider.com",
        "api.good-provider.com@127.0.0.1",
        "@api.good-provider.com",
        "api_good.com",
    ];
    let suffixes = [
        "",
        ":443",
        ":8443",
        ":80",
        ":0443",
        ":443:443",
        ".",
        "/v1",
        "?q=1",
        "#frag",
        "@evil.com",
        "\r\nX-Injected: 1",
        " ",
        "%61",
    ];

    // Two fixed positive controls exercise the acceptance branch before fuzzing.
    let ctrl = Sandbox::new("pbt-origin-ctrl").expect("origin control sandbox");
    for (name, origin) in [
        ("good-a", "https://api.good-provider.com"),
        ("good-b", "https://api.good-provider.com:443"),
    ] {
        let file = origin_config(&ctrl, &format!("{name}.json"), origin).expect("config");
        let out = add_from_config(&ctrl, name, &file, origin).expect("provider add");
        out.assert_ok(prop);
        assert_eq!(
            ok_json(&out, prop),
            json!({"installed": name}),
            "{prop}: fixed positive control {origin}"
        );
        assert_mode(&provider_file(&ctrl, name), 0o600, prop);
        assert!(provider_file(&ctrl, name).is_file(), "{prop}");
    }

    bb_property(
        "P-BB-25D-05-PBT-SSRF",
        14,
        gens::tuple((
            gens::usize_range(0..=schemes.len() - 1),
            gens::usize_range(0..=hosts.len() - 1),
            gens::usize_range(0..=suffixes.len() - 1),
        )),
        |_cx, (scheme_idx, host_idx, suffix_idx)| {
            let scheme = schemes[scheme_idx];
            let host = hosts[host_idx];
            let suffix = suffixes[suffix_idx];
            let origin = format!("{scheme}{host}{suffix}");
            let expected_ok = scheme == "https://"
                && host == "api.good-provider.com"
                && (suffix.is_empty() || suffix == ":443");
            let sb = Sandbox::new("pbt-origin").expect("origin sandbox");
            let file = origin_config(&sb, "candidate.json", &origin).expect("candidate config");
            let out = add_from_config(&sb, "bad", &file, &origin).expect("provider add");
            let path = provider_file(&sb, "bad");
            if expected_ok {
                prop_assert_eq!(out.code, Some(0), "P-BB-25D-05: {}", origin);
                let value = ok_json(&out, prop);
                prop_assert_eq!(
                    &value,
                    &json!({"installed": "bad"}),
                    "P-BB-25D-05: {}",
                    origin
                );
                prop_assert!(
                    path.is_file(),
                    "P-BB-25D-05: {} missing provider file",
                    origin
                );
                prop_assert_eq!(mode_of(&path), 0o600, "P-BB-25D-05: {} mode", origin);
                let show = ok_json(
                    &sb.ba(&["--session", "film", "farm", "provider", "show", "bad"])
                        .expect("provider show"),
                    prop,
                );
                prop_assert_eq!(
                    &show["origin"],
                    &json!(origin.as_str()),
                    "P-BB-25D-05: {}",
                    origin
                );
            } else {
                let err = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
                prop_assert!(
                    err["error"]["message"]
                        .as_str()
                        .is_some_and(|m| m.contains("expected a public HTTPS provider origin")),
                    "P-BB-25D-05: non-public origin {} got {}",
                    origin,
                    err
                );
                prop_assert!(
                    !path.exists(),
                    "P-BB-25D-05: {} created provider file",
                    origin
                );
                let providers = sb.config_home.join("baku/farm/providers");
                prop_assert!(
                    !providers.is_dir()
                        || dir_entries(&providers)
                            .iter()
                            .all(|name| !name.ends_with(".json")),
                    "P-BB-25D-05: {} left provider JSON in {}",
                    origin,
                    providers.display()
                );
            }
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-25D-05: image refs and metadata injection boundaries
// ---------------------------------------------------------------------------

#[test]
fn p_bb_25d_05_image_ref_and_metadata_injection_boundaries() -> Result<()> {
    let prop = "P-BB-25D-05";
    let sb = Sandbox::new("t25d05-image-meta")?;
    let lab_file = provider_file(&sb, "lab");
    let add = sb.ba(&[
        "--session",
        "film",
        "farm",
        "provider",
        "add",
        "lab",
        "--builtin",
        "runpod",
        "--api-key-env",
        KEY_ENV,
        "--image",
        IMAGE,
        "--namespace",
        "studio",
        "--funding-project",
        "isolated",
    ])?;
    assert_eq!(ok_json(&add, prop), json!({"installed": "lab"}));

    // Exact documented image contract: tags (including unpinned) and uppercase
    // hex digests are accepted today; malformed/injection refs are rejected.
    let accepted_images = vec![
        "repo/img:0.0.0-dev-119".to_owned(),
        "repo/img:latest".to_owned(),
        "worker:dev".to_owned(),
        "registry.local:5000/team/worker:v1".to_owned(),
        format!("repo/img@sha256:{}", "a".repeat(64)),
        format!("repo/img:v1@sha256:{}", "0".repeat(64)),
        format!("repo/img@sha256:{}", "A".repeat(64)),
    ];
    let mut current_image = IMAGE.to_owned();
    for image in &accepted_images {
        let out = sb.ba(&[
            "--session",
            "film",
            "farm",
            "provider",
            "set-image",
            "lab",
            image,
        ])?;
        assert_eq!(
            ok_json(&out, prop),
            json!({"provider": "lab", "image": image}),
            "{prop}: accepted image {image:?}"
        );
        let show = ok_json(
            &sb.ba(&[
                "--session",
                "film",
                "farm",
                "provider",
                "show",
                "lab",
            ])?,
            prop,
        );
        assert_eq!(show["image"], json!(image), "{prop}: show image {image:?}");
        let saved = read_json(&lab_file);
        assert_eq!(
            saved["config"]["image"],
            json!(image),
            "{prop}: persisted image {image:?}"
        );
        current_image = image.clone();
    }

    let mut rejected_images = vec![
        String::new(),
        "latest".into(),
        "repo/img".into(),
        "repo/img:".into(),
        "repo/img:-bad".into(),
        "repo/img:.bad".into(),
        "repo/../img:v1".into(),
        "../repo/img:v1".into(),
        "repo/img:v1;rm".into(),
        "repo/img:v1; rm -rf /".into(),
        "repo/img:v1$(id)".into(),
        "repo/img:v1`id`".into(),
        "repo/img:v1\n".into(),
        "repo/img:v1\r\n".into(),
        "repo/ img:v1".into(),
        "repo/img: v1".into(),
        "repo/img:v1:extra".into(),
        "repo/img@sha256:".into(),
        format!("repo/img@sha256:{}", "a".repeat(63)),
        format!("repo/img@sha256:{}", "a".repeat(65)),
        format!("repo/img@sha256:{}g", "a".repeat(63)),
        format!("repo/img@sha512:{}", "a".repeat(128)),
        format!("repo/img@SHA256:{}", "a".repeat(64)),
        format!("repo/img@md5:{}", "a".repeat(32)),
        format!("repo/img:{}", "a".repeat(129)),
        format!("{}:v1", "a".repeat(256)),
        "registry.local:123456/img:v1".into(),
    ];
    rejected_images.push(format!("repo/img:v1{}", " ".repeat(512)));

    for image in &rejected_images {
        let out = sb.ba(&[
            "--session",
            "film",
            "farm",
            "provider",
            "set-image",
            "lab",
            image,
        ])?;
        let err = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
        assert!(
            err["error"]["message"]
                .as_str()
                .is_some_and(|m| m.contains("invalid worker image")),
            "{prop}: rejected image {image:?} got {err}"
        );
        let saved = read_json(&lab_file);
        assert_eq!(
            saved["config"]["image"],
            json!(current_image),
            "{prop}: rejected image {image:?} mutated provider file"
        );
    }
    let show = ok_json(
        &sb.ba(&[
            "--session", "film", "farm", "provider", "show", "lab",
        ])?,
        prop,
    );
    assert_eq!(show["image"], json!(current_image), "{prop}");

    for bad in ["latest", "repo/img:v1;rm", "repo/img:v1$(id)"] {
        let out = sb.ba(&[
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
            "--dry-run",
            "--image",
            bad,
        ])?;
        let _ = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
        let out = sb.ba(&[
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
            "--dry-run",
            "--cloud-image",
            bad,
        ])?;
        let _ = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
    }

    // Provider name / namespace / funding-project / region injection attempts.
    let long_name = "a".repeat(41);
    let bad_names = ["../evil", "Bad", "bad;name", long_name.as_str()];
    for name in bad_names {
        let out = sb.ba(&[
            "--session",
            "film",
            "farm",
            "provider",
            "add",
            name,
            "--builtin",
            "runpod",
            "--api-key-env",
            KEY_ENV,
            "--image",
            IMAGE,
        ])?;
        let _ = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
        assert!(
            !provider_file(&sb, "bad").exists()
                && !provider_file(&sb, "Bad").exists()
                && !provider_file(&sb, "bad;name").exists()
                && !provider_file(&sb, &long_name).exists(),
            "{prop}: rejected provider name {name:?} created file"
        );
    }
    let bad_adds = [
        ("namespace-space", "--namespace", "bad space"),
        ("namespace-dots", "--namespace", ".."),
        ("funding", "--funding-project", "bad;id"),
        ("region-semicolon", "--cloud-region", "EU;rm -rf /"),
        ("region-slash", "--cloud-region", "EU/"),
        ("region-comma", "--cloud-region", "EU-RO-1,"),
    ];
    for (label, flag, value) in bad_adds {
        let out = sb.ba(&[
            "--session",
            "film",
            "farm",
            "provider",
            "add",
            "bad",
            "--builtin",
            "runpod",
            "--api-key-env",
            KEY_ENV,
            "--image",
            IMAGE,
            flag,
            value,
        ])?;
        let _ = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
        assert!(
            !provider_file(&sb, "bad").exists(),
            "{prop}: {label} installed bad provider"
        );
    }

    // Custom adapter with shared-volume slots: mount allowlist and injection.
    let mut vol_config: Value = serde_json::from_str(CUSTOM_CONFIG)?;
    vol_config["adapter"]["create"]["body"]["volume_id"] =
        json!("/mounts/network/0/volumeId");
    vol_config["adapter"]["create"]["body"]["volume_mount"] =
        json!("/mounts/network/0/path");
    let vol_file = sb.write_file("volume-provider.json", serde_json::to_vec(&vol_config)?)?;
    let vol_file_s = path_str(&vol_file);
    for spec in ["v1:/etc/passwd", "v1:/opt/baku", "v1:/"] {
        let out = sb.ba(&[
            "--session",
            "film",
            "farm",
            "provider",
            "add",
            "vol",
            "--file",
            &vol_file_s,
            "--origin",
            "https://gateway.example.com",
            "--api-key-env",
            KEY_ENV,
            "--image",
            IMAGE,
            "--cloud-volume",
            spec,
        ])?;
        let _ = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
        assert!(
            !provider_file(&sb, "vol").exists(),
            "{prop}: bad volume {spec} installed provider"
        );
    }
    let out = sb.ba(&[
        "--session",
        "film",
        "farm",
        "provider",
        "add",
        "vol",
        "--file",
        &vol_file_s,
        "--origin",
        "https://gateway.example.com",
        "--api-key-env",
        KEY_ENV,
        "--image",
        IMAGE,
        "--volume-id",
        "v1",
        "--volume-mount",
        "/etc/passwd",
    ])?;
    let _ = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
    assert!(!provider_file(&sb, "vol").exists(), "{prop}");
    let out = sb.ba(&[
        "--session",
        "film",
        "farm",
        "provider",
        "add",
        "vol",
        "--file",
        &vol_file_s,
        "--origin",
        "https://gateway.example.com",
        "--api-key-env",
        KEY_ENV,
        "--image",
        IMAGE,
        "--cloud-volume",
        "v1:/mnt/cache",
    ])?;
    assert_eq!(ok_json(&out, prop), json!({"installed": "vol"}));
    let vol_show = ok_json(
        &sb.ba(&[
            "--session",
            "film",
            "farm",
            "provider",
            "show",
            "vol",
        ])?,
        prop,
    );
    assert_eq!(vol_show["presets"]["render"]["volume_id"], "v1", "{prop}");
    assert_eq!(
        vol_show["presets"]["render"]["volume_mount"],
        "/mnt/cache",
        "{prop}"
    );

    // Preset file injection, duplicate keys, and invalid preset names.
    let lab_before = fs::read(&lab_file)?;
    let bad_gpu = sb.write_file(
        "preset-bad-gpu.json",
        r#"{"gpu":"RTX;rm","vram_gb":32,"disk_gb":50,"cloud":"SECURE","max_usd_per_hour":"2.5"}"#,
    )?;
    let bad_gpu_s = path_str(&bad_gpu);
    let out = sb.ba(&[
        "--session",
        "film",
        "farm",
        "provider",
        "preset",
        "lab",
        "badgpu",
        &bad_gpu_s,
    ])?;
    let _ = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
    assert_eq!(fs::read(&lab_file)?, lab_before, "{prop}: bad gpu saved");
    let dup = sb.write_file(
        "preset-dup.json",
        r#"{"gpu":"NVIDIA A100","gpu":"NVIDIA A100","vram_gb":80,"disk_gb":50,"cloud":"SECURE","max_usd_per_hour":"2.5"}"#,
    )?;
    let dup_s = path_str(&dup);
    let out = sb.ba(&[
        "--session",
        "film",
        "farm",
        "provider",
        "preset",
        "lab",
        "dup",
        &dup_s,
    ])?;
    let _ = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
    assert_eq!(fs::read(&lab_file)?, lab_before, "{prop}: duplicate saved");
    let good_preset = sb.write_file(
        "preset-good.json",
        r#"{"gpu":"NVIDIA A100","vram_gb":80,"disk_gb":50,"cloud":"SECURE","max_usd_per_hour":"2.5"}"#,
    )?;
    let good_s = path_str(&good_preset);
    let out = sb.ba(&[
        "--session",
        "film",
        "farm",
        "provider",
        "preset",
        "lab",
        "../x",
        &good_s,
    ])?;
    let _ = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
    assert_eq!(
        fs::read(&lab_file)?,
        lab_before,
        "{prop}: invalid preset name saved"
    );

    // Region environment injection: a placement-capable provider rejects
    // malformed region values and still dry-runs a valid one.
    let sf_add = sb.ba(&[
        "--session",
        "film",
        "farm",
        "provider",
        "add",
        "sf",
        "--builtin",
        "shadeform",
        "--api-key-env",
        "BAKU_SF_API_KEY",
        "--image",
        IMAGE,
        "--namespace",
        "studio",
    ])?;
    assert_eq!(ok_json(&sf_add, prop), json!({"installed": "sf"}));
    let dry_args = [
        "--session",
        "film",
        "farm",
        "up",
        "--provider",
        "sf",
        "--preset",
        "l40s",
        "--count",
        "1",
        "--keep-warm",
        "60s",
        "--dry-run",
    ];
    let out = sb.ba_env(&dry_args, &[("BAKU_CLOUD_REGION", Some("EU;rm -rf /"))])?;
    let _ = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
    let out = sb.ba_env(&dry_args, &[("BAKU_CLOUD_REGION", Some("US"))])?;
    let dry = ok_json(&out, prop);
    assert_eq!(dry["dry_run"], true, "{prop}");
    assert_eq!(dry["provider"], "sf", "{prop}");
    assert_eq!(dry["region"], "US", "{prop}");

    // No stray config files outside the provider registry, and no injection
    // payload persisted anywhere in config/state/runtime/logs.
    let providers_dir = sb.config_home.join("baku/farm/providers");
    let json_files: Vec<String> = dir_entries(&providers_dir)
        .into_iter()
        .filter(|name| name.ends_with(".json"))
        .collect();
    assert_eq!(
        json_files,
        vec!["lab.json", "sf.json", "vol.json"],
        "{prop}: unexpected provider registry files"
    );
    for path in walk_regular_files(&sb.config_home) {
        assert!(
            path.starts_with(&providers_dir),
            "{prop}: stray config file {}",
            path.display()
        );
    }
    let injection_needles: [&[u8]; 3] = [b";rm", b"$(id)", b"`id`"];
    scan_no_secret(
        &[
            sb.config_home.as_path(),
            sb.state_dir.as_path(),
            sb.runtime_dir.as_path(),
            sb.logs_dir.as_path(),
        ],
        &injection_needles,
        &[],
        prop,
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// P-BB-25D-05: suspected live bug probe (credential guard on set-image)
// ---------------------------------------------------------------------------

#[test]
#[ignore = "known-bug: crates/ba-cli/src/cloud/registry.rs:541-548 provider set-image omits the credential-in-metadata check enforced by provider add (registry.rs:359-365), storing the API key in provider metadata and echoing it"]
fn p_bb_25d_05_set_image_rejects_embedded_credential() -> Result<()> {
    let prop = "P-BB-25D-05";
    let sb = Sandbox::with_opts(
        "t25d05-setimage-guard",
        SandboxOpts {
            extra_env: vec![(GUARD_ENV.to_owned(), GUARD_SECRET.to_owned())],
            timeout: Some(Duration::from_secs(60)),
            ..SandboxOpts::default()
        },
    )?;
    let add_bad_image = format!("example.org/team/worker:{GUARD_SECRET}");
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
        GUARD_ENV,
        "--image",
        &add_bad_image,
    ])?;
    let err = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
    assert!(
        err["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("credential cannot occur in provider metadata")),
        "{prop}: add-time credential guard missing: {err}"
    );
    assert!(
        !provider_file(&sb, "lab").exists(),
        "{prop}: credential-bearing add installed provider"
    );

    let add = sb.ba(&[
        "--session",
        "film",
        "farm",
        "provider",
        "add",
        "lab",
        "--builtin",
        "runpod",
        "--api-key-env",
        GUARD_ENV,
        "--image",
        IMAGE,
    ])?;
    assert_eq!(ok_json(&add, prop), json!({"installed": "lab"}));

    let out = sb.ba(&[
        "--session",
        "film",
        "farm",
        "provider",
        "set-image",
        "lab",
        &add_bad_image,
    ])?;
    let err = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
    assert!(
        err["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("credential cannot occur in provider metadata")),
        "{prop}: set-image accepted credential in metadata: {err}"
    );
    assert!(!out.stdout.contains(GUARD_SECRET) && !out.stderr.contains(GUARD_SECRET));
    let show = ok_json(
        &sb.ba(&[
            "--session",
            "film",
            "farm",
            "provider",
            "show",
            "lab",
        ])?,
        prop,
    );
    assert_eq!(show["image"], IMAGE, "{prop}: rejected image was persisted");
    let raw = fs::read_to_string(provider_file(&sb, "lab"))?;
    assert!(
        !raw.contains(GUARD_SECRET),
        "{prop}: credential persisted in provider file"
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// P-BB-25D-05: credential never leaks to CLI, files, or saved scene
// ---------------------------------------------------------------------------

#[test]
fn p_bb_25d_05_credential_never_leaks_to_cli_files_or_saved_scene() -> Result<()> {
    let prop = "P-BB-25D-05";
    let Some(_real) = require_cycles(prop) else {
        return Ok(());
    };
    require_blood(prop);
    let sb = Sandbox::with_opts(
        "t25d05-credential",
        SandboxOpts {
            extra_env: vec![
                (SENTINEL_ENV.to_owned(), SENTINEL.to_owned()),
                ("RUNPOD_API_KEY".to_owned(), RUNPOD_SENTINEL.to_owned()),
            ],
            timeout: Some(Duration::from_secs(60)),
            ..SandboxOpts::default()
        },
    )?;

    for bad_env in ["RUNPOD_API_KEY", "BAKU_FARM_MOCK_HTTP"] {
        let out = sb.ba(&[
            "--session",
            "film",
            "farm",
            "provider",
            "add",
            "bad",
            "--builtin",
            "runpod",
            "--api-key-env",
            bad_env,
            "--image",
            IMAGE,
        ])?;
        let _ = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
        assert!(
            !provider_file(&sb, "bad").exists(),
            "{prop}: rejected key env {bad_env} installed provider"
        );
    }

    let add = sb.ba(&[
        "--session",
        "film",
        "farm",
        "provider",
        "add",
        "lab",
        "--builtin",
        "runpod",
        "--api-key-env",
        SENTINEL_ENV,
        "--image",
        IMAGE,
        "--funding-project",
        "isolated",
    ])?;
    assert_eq!(ok_json(&add, prop), json!({"installed": "lab"}));
    assert_output_clean(&add, &[SENTINEL, RUNPOD_SENTINEL], prop);

    let list_out = sb.ba(&["--session", "film", "farm", "provider", "list"])?;
    let list = ok_json(&list_out, prop);
    assert_eq!(list["installed"], json!(["lab"]), "{prop}");
    assert_output_clean(&list_out, &[SENTINEL, RUNPOD_SENTINEL], prop);

    let show_out = sb.ba(&[
        "--session",
        "film",
        "farm",
        "provider",
        "show",
        "lab",
    ])?;
    let show = ok_json(&show_out, prop);
    assert_eq!(show["provider"], "lab", "{prop}");
    assert_eq!(show["origin"], "https://api.runpod.io", "{prop}");
    assert!(show.get("api_key_env").is_none(), "{prop}: show leaked key env name");
    assert_output_clean(&show_out, &[SENTINEL, RUNPOD_SENTINEL], prop);
    assert!(!show.to_string().contains(SENTINEL_ENV), "{prop}");

    let lab_file = provider_file(&sb, "lab");
    let providers_dir = lab_file.parent().expect("providers dir");
    assert_mode(&lab_file, 0o600, prop);
    assert_mode(providers_dir, 0o700, prop);
    let raw_provider = fs::read_to_string(&lab_file)?;
    let wrapper: Value = serde_json::from_str(&raw_provider)?;
    assert_eq!(wrapper["config"]["api_key_env"], SENTINEL_ENV, "{prop}");
    assert!(!raw_provider.contains(SENTINEL), "{prop}: sentinel in provider file");
    assert!(!raw_provider.contains(RUNPOD_SENTINEL), "{prop}");

    let cloud_dir = sb.state_dir.join("farm/cloud");
    let ledger_path = cloud_dir.join("ledger-lab.bin");
    assert_mode(&cloud_dir, 0o700, prop);
    assert_mode(&ledger_path, 0o600, prop);
    let ledger = read_ledger(&sb, "lab")?;
    assert_eq!(ledger["instances"], json!([]), "{prop}");
    assert_eq!(ledger["spent_micro"], 0, "{prop}");

    let status_provider_out = sb.ba(&[
        "--session",
        "film",
        "farm",
        "status",
        "--provider",
        "lab",
    ])?;
    let status_provider = ok_json(&status_provider_out, prop);
    assert_eq!(status_provider["instances"], json!([]), "{prop}");
    assert_output_clean(&status_provider_out, &[SENTINEL, RUNPOD_SENTINEL], prop);

    let dry_out = sb.ba(&[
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
        "--dry-run",
    ])?;
    let dry = ok_json(&dry_out, prop);
    assert_eq!(dry["dry_run"], true, "{prop}");
    assert!(dry.get("api_key_env").is_none(), "{prop}");
    assert_output_clean(&dry_out, &[SENTINEL, RUNPOD_SENTINEL], prop);

    let ba_status_out = sb.ba(&["status"])?;
    let ba_status = ok_json(&ba_status_out, prop);
    assert!(ba_status.get("session_id").is_some(), "{prop}");
    assert_output_clean(&ba_status_out, &[SENTINEL, RUNPOD_SENTINEL], prop);

    let scene_out = sb.run_blood("art", SCENE_BLOOD, &["--no-qa"])?;
    scene_out.assert_ok(prop);
    assert_output_clean(&scene_out, &[SENTINEL, RUNPOD_SENTINEL], prop);
    let blend_path = sb.path("art.blend");
    let blend_s = path_str(&blend_path);
    let save_out = sb.ba_json("art", "session.save", &json!({"path": blend_s}))?;
    let saved = ok_json(&save_out, prop);
    assert!(
        saved["bytes"].as_u64().is_some_and(|b| b > 0),
        "{prop}: session.save returned empty bytes: {saved}"
    );
    assert_output_clean(&save_out, &[SENTINEL, RUNPOD_SENTINEL], prop);
    let info = read_blend(&blend_path)?;
    assert!(info.has_endb, "{prop}: saved .blend missing ENDB");
    assert!(info.block_count > 0, "{prop}: saved .blend has no blocks");

    let art_status_out = sb.ba(&["--session", "art", "status"])?;
    let _ = ok_json(&art_status_out, prop);
    assert_output_clean(&art_status_out, &[SENTINEL, RUNPOD_SENTINEL], prop);

    scan_no_secret(
        &[
            sb.config_home.as_path(),
            sb.state_dir.as_path(),
            sb.runtime_dir.as_path(),
            sb.logs_dir.as_path(),
            sb.work_dir.as_path(),
            sb.root.as_path(),
        ],
        &[SENTINEL.as_bytes()],
        &[],
        prop,
    );
    assert!(
        !file_contains(&blend_path, SENTINEL.as_bytes()),
        "{prop}: sentinel embedded in saved .blend"
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// P-BB-25D-05: redirects, oversize, echo redaction and full disk scan
// ---------------------------------------------------------------------------

#[derive(Clone)]
enum QuoteFault {
    Ok,
    Redirect(u16, String),
    Oversize,
    Echo { code: u16, plain: bool },
}

#[derive(Clone)]
enum CreateFaultMode {
    Redirect(u16, String),
    Echo { code: u16, plain: bool },
}

#[derive(Clone)]
enum ListFault {
    Ok,
    Redirect(u16, String),
}

struct FaultCtl {
    quote: QuoteFault,
    create: CreateFaultMode,
    list: ListFault,
    hits: usize,
    quotes: usize,
    creates: usize,
    lists: usize,
    tokens: Vec<String>,
    saw_auth: bool,
}

impl FaultCtl {
    fn new() -> Self {
        Self {
            quote: QuoteFault::Ok,
            create: CreateFaultMode::Echo {
                code: 500,
                plain: false,
            },
            list: ListFault::Ok,
            hits: 0,
            quotes: 0,
            creates: 0,
            lists: 0,
            tokens: Vec::new(),
            saw_auth: false,
        }
    }
}

fn echo_response(code: u16, plain: bool, key: &str, token: &str) -> HttpResponse {
    let (content_type, body) = if plain {
        let text = if token.is_empty() {
            format!("upstream plain refusal secret-field raw-request {key} bkt1_plain_marker")
        } else {
            format!("upstream plain refusal secret-field raw-request {key} token {token}")
        };
        ("text/plain", text.into_bytes())
    } else {
        let payload = json!({
            "detail": format!("quota {key} token {token}"),
            "error": {"message": format!("nested {key} token {token}")},
            "message": format!("m {key} token {token}"),
            "secret": format!("secret-field {key} token {token}"),
            "env": {"BAKU_JOIN_TOKEN": token},
            "request": format!("raw-request {key} token {token}"),
        });
        (
            "application/json",
            serde_json::to_vec(&payload).unwrap_or_default(),
        )
    };
    let mut resp = HttpResponse::bytes(code, content_type, body)
        .with_header("X-Echo-Key", key)
        .with_header("Set-Cookie", format!("k={key}"));
    if !token.is_empty() {
        resp = resp.with_header("X-Echo-Token", token);
    }
    resp
}

fn fault_handler(
    ctl: Arc<Mutex<FaultCtl>>,
) -> impl Fn(&HttpRequest) -> HttpAction + Send + Sync + 'static {
    move |req| {
        let Ok(mut g) = ctl.lock() else {
            return HttpAction::Reply(HttpResponse::json(
                500,
                &json!({"detail": "poisoned fault state"}),
            ));
        };
        g.hits += 1;
        let bearer = format!("Bearer {KEY}");
        if req.header("authorization") == Some(bearer.as_str()) {
            g.saw_auth = true;
        }
        if req.method == "GET" && req.path == "/v1/rates/render" {
            g.quotes += 1;
            let mode = g.quote.clone();
            drop(g);
            return match mode {
                QuoteFault::Ok => HttpAction::Reply(HttpResponse::json(
                    200,
                    &json!({"sku": "render", "vram_gb": 96, "hourly_micro_usd": 1_550_000}),
                )),
                QuoteFault::Redirect(code, target) => HttpAction::Reply(
                    HttpResponse::json(code, &json!({"location": target}))
                        .with_header("Location", target)
                        .with_header("X-Echo-Key", KEY),
                ),
                QuoteFault::Oversize => HttpAction::Reply(HttpResponse::bytes(
                    200,
                    "application/json",
                    vec![b' '; 4 * 1024 * 1024 + 1],
                )),
                QuoteFault::Echo { code, plain } => {
                    HttpAction::Reply(echo_response(code, plain, KEY, ""))
                }
            };
        }
        if req.method == "POST" && req.path == "/v1/leases" {
            g.creates += 1;
            let token = req
                .json()
                .ok()
                .and_then(|value| {
                    value
                        .pointer("/secrets/BAKU_JOIN_TOKEN")
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                })
                .unwrap_or_default();
            if !token.is_empty() && !g.tokens.contains(&token) {
                g.tokens.push(token.clone());
            }
            let mode = g.create.clone();
            drop(g);
            return match mode {
                CreateFaultMode::Redirect(code, target) => HttpAction::Reply(
                    HttpResponse::json(code, &json!({"location": target}))
                        .with_header("Location", target)
                        .with_header("X-Echo-Key", KEY),
                ),
                CreateFaultMode::Echo { code, plain } => {
                    HttpAction::Reply(echo_response(code, plain, KEY, &token))
                }
            };
        }
        if req.method == "GET" && req.path == "/v1/leases" {
            g.lists += 1;
            let mode = g.list.clone();
            drop(g);
            return match mode {
                ListFault::Ok => HttpAction::Reply(HttpResponse::json(200, &json!([]))),
                ListFault::Redirect(code, target) => HttpAction::Reply(
                    HttpResponse::json(code, &json!({"location": target}))
                        .with_header("Location", target)
                        .with_header("X-Echo-Key", KEY),
                ),
            };
        }
        drop(g);
        HttpAction::Reply(HttpResponse::json(
            404,
            &json!({"detail": "unexpected fault route"}),
        ))
    }
}

fn fault_counts(ctl: &Arc<Mutex<FaultCtl>>) -> (usize, usize, usize, usize) {
    let g = ctl.lock().expect("fault ctl");
    (g.hits, g.quotes, g.creates, g.lists)
}

fn set_quote_fault(ctl: &Arc<Mutex<FaultCtl>>, fault: QuoteFault) {
    ctl.lock().expect("fault ctl").quote = fault;
}

fn set_create_fault(ctl: &Arc<Mutex<FaultCtl>>, fault: CreateFaultMode) {
    ctl.lock().expect("fault ctl").create = fault;
}

fn set_list_fault(ctl: &Arc<Mutex<FaultCtl>>, fault: ListFault) {
    ctl.lock().expect("fault ctl").list = fault;
}

fn assert_live_pids_secret_free(
    sb: &Sandbox,
    mock: &CloudMock,
    secrets: &[&str],
    prop: &str,
) {
    let mut pids = sandbox_pids(sb);
    let guard = mock.lock();
    for machine in &guard.machines {
        if let Some(pid) = machine.pid {
            pids.push(pid);
        }
        if let Some(pod) = &machine.pod {
            pids.push(pod.pid);
            pids.extend(sandbox_pids(&pod.sb));
        }
    }
    drop(guard);
    pids.sort_unstable();
    pids.dedup();
    assert!(
        !pids.is_empty(),
        "{prop}: expected live pod or broker processes"
    );
    let mut checked = 0usize;
    for pid in pids {
        let cmd = pid_command(pid);
        if cmd.is_empty() {
            continue;
        }
        checked += 1;
        for secret in secrets {
            assert!(
                !secret.is_empty() && !cmd.contains(secret),
                "{prop}: process {pid} argv leaked a secret"
            );
        }
    }
    assert!(
        checked > 0,
        "{prop}: could not inspect any live process command line"
    );
}

#[test]
#[ignore = "cloud-mock"]
fn cloud_mock_bb_25d_05_redirects_oversize_echo_redaction_and_full_disk_scan() -> Result<()> {
    let prop = "P-BB-25D-05";
    let bins = require_cloud_mock(prop);
    let Some(_real) = require_cycles(prop) else {
        return Ok(());
    };
    require_blood(prop);

    let trap = MockHttpServer::start(|_req| {
        HttpAction::Reply(HttpResponse::json(
            200,
            &json!({"detail": "redirect trap must never be reached"}),
        ))
    })?;
    let trap_url = trap.url();
    let meta_target =
        "http://169.254.169.254/latest/meta-data/iam/security-credentials/".to_owned();

    let ctl = Arc::new(Mutex::new(FaultCtl::new()));
    let primary = MockHttpServer::start(fault_handler(Arc::clone(&ctl)))?;
    let sb = Sandbox::with_opts(
        "t25d05-faults",
        SandboxOpts {
            bins: Some(bins.clone()),
            extra_env: vec![
                ("BAKU_FARM_MOCK_HTTP".to_owned(), primary.host_port()),
                (KEY_ENV.to_owned(), KEY.to_owned()),
            ],
            timeout: Some(Duration::from_secs(60)),
            ..SandboxOpts::default()
        },
    )?;
    sb.write_farm_policy(&json!({"loopback": true, "device": "CPU"}))?;
    assert_eq!(
        install_lab(&sb, Api::Custom, &[], prop),
        json!({"installed": "lab"})
    );
    let up_args = [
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
    ];

    // Quote redirects, including a metadata-service target.
    let redirect_targets = [
        (301u16, format!("{trap_url}/steal")),
        (302, format!("{trap_url}/steal")),
        (307, format!("{trap_url}/steal")),
        (308, format!("{trap_url}/steal")),
        (307, meta_target.clone()),
    ];
    for (code, target) in redirect_targets {
        set_quote_fault(&ctl, QuoteFault::Redirect(code, target));
        let before = fault_counts(&ctl);
        let out = sb.ba(&up_args)?;
        let err = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
        assert!(
            err["error"]["message"]
                .as_str()
                .is_some_and(|m| m.contains("provider rejected the request")),
            "{prop}: quote redirect {code} got {err}"
        );
        assert_output_clean(&out, &[KEY, "bkt1_"], prop);
        let after = fault_counts(&ctl);
        assert_eq!(after.0 - before.0, 1, "{prop}: quote redirect {code} hits");
        assert_eq!(after.1 - before.1, 1, "{prop}: quote redirect {code} quotes");
        assert_eq!(after.2 - before.2, 0, "{prop}: quote redirect {code} creates");
        assert_eq!(trap.request_count(), 0, "{prop}: redirect {code} followed");
        let ledger = read_ledger(&sb, "lab")?;
        assert_eq!(ledger["instances"], json!([]), "{prop}");
        assert_eq!(ledger["spent_micro"], 0, "{prop}");
    }

    // Oversized 2xx body is refused by the bounded reader.
    set_quote_fault(&ctl, QuoteFault::Oversize);
    let before = fault_counts(&ctl);
    let out = sb.ba(&up_args)?;
    let err = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
    assert!(
        err["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("could not read bounded provider response")),
        "{prop}: oversize response got {err}"
    );
    assert_output_clean(&out, &[KEY], prop);
    let after = fault_counts(&ctl);
    assert_eq!(after.0 - before.0, 1, "{prop}: oversize hits");
    assert_eq!(trap.request_count(), 0, "{prop}: oversize hit trap");
    let ledger = read_ledger(&sb, "lab")?;
    assert_eq!(ledger["instances"], json!([]), "{prop}");
    assert_eq!(ledger["spent_micro"], 0, "{prop}");

    // Quote status echoes (JSON and plain text) carry the key and headers but
    // never surface in CLI output or persisted state.
    let quote_echo_cases = [
        (400u16, false, "provider catalog unavailable"),
        (401, false, "provider rejected the request"),
        (401, true, "provider rejected the request"),
        (500, false, "provider rejected the request"),
        (500, true, "provider rejected the request"),
        (429, false, "provider catalog unavailable"),
        (503, false, "provider catalog unavailable"),
    ];
    for (code, plain, expected) in quote_echo_cases {
        set_quote_fault(&ctl, QuoteFault::Echo { code, plain });
        let before = fault_counts(&ctl);
        let out = sb.ba(&up_args)?;
        let err = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
        let message = err["error"]["message"].as_str().unwrap_or("");
        assert!(
            message.contains(expected),
            "{prop}: quote echo {code}/{plain} expected {expected}, got {message}"
        );
        assert_output_clean(&out, &[KEY, "bkt1_"], prop);
        let after = fault_counts(&ctl);
        assert_eq!(after.0 - before.0, 1, "{prop}: quote echo {code} hits");
        assert_eq!(trap.request_count(), 0, "{prop}: quote echo hit trap");
        let ledger = read_ledger(&sb, "lab")?;
        assert_eq!(ledger["instances"], json!([]), "{prop}");
        assert_eq!(ledger["spent_micro"], 0, "{prop}");
    }

    // Create-path refusals echo the key and the real invite token in body and
    // headers; both must be redacted (JSON) or entirely withheld (plain text).
    let create_echo_cases = [
        (400u16, false),
        (403, true),
        (404, false),
        (409, true),
        (422, false),
    ];
    for (code, plain) in create_echo_cases {
        set_quote_fault(&ctl, QuoteFault::Ok);
        set_create_fault(&ctl, CreateFaultMode::Echo { code, plain });
        let before = fault_counts(&ctl);
        let tokens_before = ctl.lock().expect("fault ctl").tokens.len();
        let out = sb.ba(&up_args)?;
        let err = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
        let message = err["error"]["message"].as_str().unwrap_or("");
        assert!(
            message.contains(&format!("provider refused create (HTTP {code})")),
            "{prop}: create echo {code}/{plain} got {message}"
        );
        if !plain {
            assert!(
                message.contains("[redacted]"),
                "{prop}: create echo {code} did not redact: {message}"
            );
        }
        assert!(
            message.chars().count() < 400,
            "{prop}: refusal not bounded ({} chars)",
            message.chars().count()
        );
        let tokens = {
            let g = ctl.lock().expect("fault ctl");
            assert!(
                g.tokens.len() > tokens_before,
                "{prop}: primary did not capture invite token"
            );
            g.tokens.clone()
        };
        let token = tokens.last().expect("captured token").as_str();
        assert!(token.starts_with("bkt1_"), "{prop}: unexpected invite token");
        assert_output_clean(
            &out,
            &[KEY, token, "bkt1_", "secret-field", "raw-request"],
            prop,
        );
        for needle in [KEY, token, "bkt1_", "secret-field", "raw-request"] {
            assert!(
                !message.contains(needle),
                "{prop}: create echo {code}/{plain} leaked {needle}"
            );
        }
        let after = fault_counts(&ctl);
        assert!(after.0 - before.0 >= 2, "{prop}: create echo {code} hits: {}", after.0 - before.0);
        assert_eq!(after.1 - before.1, 1, "{prop}: create echo {code} quotes");
        assert_eq!(after.2 - before.2, 1, "{prop}: create echo {code} creates");
        assert_eq!(trap.request_count(), 0, "{prop}: create echo hit trap");
        let ledger = read_ledger(&sb, "lab")?;
        assert_eq!(ledger["instances"], json!([]), "{prop}");
        assert_eq!(ledger["spent_micro"], 0, "{prop}");
    }

    // Create redirects are ambiguous HTTP failures: refused without following,
    // then explicitly reconciled back to an empty ledger.
    let create_redirects = [
        (301u16, format!("{trap_url}/steal")),
        (302, format!("{trap_url}/steal")),
        (307, format!("{trap_url}/steal")),
        (308, format!("{trap_url}/steal")),
        (308, meta_target.clone()),
    ];
    for (code, target) in create_redirects {
        set_quote_fault(&ctl, QuoteFault::Ok);
        set_create_fault(&ctl, CreateFaultMode::Redirect(code, target));
        let before = fault_counts(&ctl);
        let out = sb.ba(&up_args)?;
        let err = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
        let message = err["error"]["message"].as_str().unwrap_or("");
        assert!(
            message.contains("create unconfirmed") || message.contains("reserved for reconciliation"),
            "{prop}: create redirect {code} got {message}"
        );
        assert_output_clean(&out, &[KEY, "bkt1_"], prop);
        let after = fault_counts(&ctl);
        assert!(after.0 - before.0 >= 2, "{prop}: create redirect {code} hits: {}", after.0 - before.0);
        assert_eq!(after.1 - before.1, 1, "{prop}: create redirect {code} quotes");
        assert_eq!(after.2 - before.2, 1, "{prop}: create redirect {code} creates");
        assert_eq!(trap.request_count(), 0, "{prop}: create redirect {code} followed");
        let rec = sb.ba(&[
            "--session",
            "film",
            "farm",
            "reconcile",
            "--provider",
            "lab",
        ])?;
        let rec_json = ok_json(&rec, prop);
        assert_output_clean(&rec, &[KEY, "bkt1_"], prop);
        assert_eq!(rec_json["instances"], json!([]), "{prop}");
        let ledger = read_ledger(&sb, "lab")?;
        assert_eq!(ledger["instances"], json!([]), "{prop}");
    }

    // Create 401/500 responses are also ambiguous; their echoed key and real
    // invite token must never surface in output or persisted logs.
    for (code, plain) in [(401u16, false), (401, true), (500, false), (500, true)] {
        set_quote_fault(&ctl, QuoteFault::Ok);
        set_create_fault(&ctl, CreateFaultMode::Echo { code, plain });
        let before = fault_counts(&ctl);
        let tokens_before = ctl.lock().expect("fault ctl").tokens.len();
        let out = sb.ba(&up_args)?;
        let err = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
        let message = err["error"]["message"].as_str().unwrap_or("");
        assert!(
            message.contains("create unconfirmed") || message.contains("reserved for reconciliation"),
            "{prop}: create echo {code}/{plain} got {message}"
        );
        let tokens = {
            let g = ctl.lock().expect("fault ctl");
            assert!(
                g.tokens.len() > tokens_before,
                "{prop}: primary did not capture invite token"
            );
            g.tokens.clone()
        };
        let token = tokens.last().expect("captured token").as_str();
        assert!(token.starts_with("bkt1_"), "{prop}: unexpected invite token");
        assert_output_clean(
            &out,
            &[KEY, token, "bkt1_", "secret-field", "raw-request"],
            prop,
        );
        for needle in [KEY, token, "bkt1_", "secret-field", "raw-request"] {
            assert!(
                !message.contains(needle),
                "{prop}: create echo {code}/{plain} leaked in message"
            );
        }
        let after = fault_counts(&ctl);
        assert!(after.0 - before.0 >= 2, "{prop}: create echo {code} hits: {}", after.0 - before.0);
        assert_eq!(after.1 - before.1, 1, "{prop}: create echo {code} quotes");
        assert_eq!(after.2 - before.2, 1, "{prop}: create echo {code} creates");
        assert_eq!(trap.request_count(), 0, "{prop}: create echo {code} hit trap");
        let rec = sb.ba(&[
            "--session",
            "film",
            "farm",
            "reconcile",
            "--provider",
            "lab",
        ])?;
        let rec_json = ok_json(&rec, prop);
        assert_output_clean(&rec, &[KEY, "bkt1_"], prop);
        assert_eq!(rec_json["instances"], json!([]), "{prop}");
        let ledger = read_ledger(&sb, "lab")?;
        assert_eq!(ledger["instances"], json!([]), "{prop}");
    }

    // List redirects: install a fresh provider name so no earlier reaper can
    // race the seeded ledger, then verify teardown refuses to follow redirects
    // and cleanly settles once faults are cleared.
    let list_cfg = sb.write_file("listlab.json", CUSTOM_CONFIG)?;
    let list_cfg_s = path_str(&list_cfg);
    let add_list = sb.ba(&[
        "--session",
        "film",
        "farm",
        "provider",
        "add",
        "listlab",
        "--file",
        &list_cfg_s,
        "--origin",
        "https://gateway.example.com",
        "--api-key-env",
        KEY_ENV,
        "--image",
        IMAGE,
        "--funding-project",
        "isolated",
    ])?;
    assert_eq!(ok_json(&add_list, prop), json!({"installed": "listlab"}));
    let now = unix_now();
    let seeded = instance_row(
        "001122334455",
        "0011223344556677",
        "00112233445566778899aabbccddeeff",
        None,
        "film",
        "render",
        1_550_000,
        now,
        false,
    );
    write_ledger(
        &sb,
        "listlab",
        &json!({
            "provider_id": "001122334455",
            "spent_micro": 0,
            "instances": [seeded],
            "updated_at": now,
        }),
    )?;
    let list_redirects = [
        (301u16, format!("{trap_url}/steal")),
        (302, meta_target.clone()),
        (307, format!("{trap_url}/steal")),
        (308, meta_target.clone()),
    ];
    for (code, target) in list_redirects {
        set_list_fault(&ctl, ListFault::Redirect(code, target));
        let before = fault_counts(&ctl);
        let out = sb.ba(&[
            "--session",
            "film",
            "farm",
            "down",
            "--provider",
            "listlab",
        ])?;
        let err = err_envelope_code(&out, prop, "VALIDATION_ERROR", 2);
        assert!(
            err["error"]["message"]
                .as_str()
                .is_some_and(|m| !m.is_empty()),
            "{prop}: list redirect {code} missing error message"
        );
        assert_output_clean(&out, &[KEY, "bkt1_"], prop);
        let after = fault_counts(&ctl);
        assert!(
            after.3 > before.3,
            "{prop}: list redirect {code} never reached provider list"
        );
        assert_eq!(trap.request_count(), 0, "{prop}: list redirect {code} followed");
        let ledger = read_ledger(&sb, "listlab")?;
        assert_eq!(
            ledger["instances"].as_array().map(Vec::len),
            Some(1),
            "{prop}: list redirect {code} cleared pending ledger row"
        );
    }
    set_list_fault(&ctl, ListFault::Ok);
    let down = sb.ba(&[
        "--session",
        "film",
        "farm",
        "down",
        "--provider",
        "listlab",
    ])?;
    let down_json = ok_json(&down, prop);
    assert_eq!(down_json["instances"], json!([]), "{prop}");
    wait_until(
        Duration::from_secs(15),
        Duration::from_millis(40),
        "seeded cloud ledger settles empty",
        || {
            read_ledger(&sb, "listlab")
                .is_ok_and(|ledger| ledger["instances"] == json!([]))
        },
    )?;
    assert!(
        ctl.lock().expect("fault ctl").saw_auth,
        "{prop}: primary never observed the bearer credential"
    );
    assert_eq!(trap.request_count(), 0, "{prop}: trap received a request");
    assert!(trap.requests().is_empty(), "{prop}: trap recorded a request");

    // Fault sandbox full-disk scan for the key and every dispatched invite token.
    let fault_tokens = ctl.lock().expect("fault ctl").tokens.clone();
    assert!(!fault_tokens.is_empty(), "{prop}: no invite tokens recorded");
    let mut fault_needles: Vec<&[u8]> = vec![KEY.as_bytes()];
    fault_needles.push(b"bkt1_");
    for token in &fault_tokens {
        fault_needles.push(token.as_bytes());
    }
    scan_no_secret(
        &[sb.root.as_path(), sb.runtime_dir.as_path()],
        &fault_needles,
        &[],
        prop,
    );

    // Real CloudMock render phase: farm up, render.sequence, farm down, live
    // argv inspection and full sandbox scan including the saved scene.
    let mock = CloudMock::new(Api::Custom, bins.clone())?;
    let sb_scan = new_cloud_home("t25d05-scan", &bins, &mock)?;
    assert_eq!(
        install_lab(&sb_scan, Api::Custom, &["--max-instances", "4"], prop),
        json!({"installed": "lab"})
    );
    let scene_out = sb_scan.run_blood("film", SCENE_BLOOD, &["--no-qa"])?;
    scene_out.assert_ok(prop);
    assert_output_clean(&scene_out, &[KEY], prop);
    let blend_path = sb_scan.path("art.blend");
    let blend_s = path_str(&blend_path);
    let save_out = sb_scan.ba_json("film", "session.save", &json!({"path": blend_s}))?;
    let saved = ok_json(&save_out, prop);
    assert!(
        saved["bytes"].as_u64().is_some_and(|b| b > 0),
        "{prop}: saved scene is empty: {saved}"
    );
    assert_output_clean(&save_out, &[KEY], prop);
    let info = read_blend(&blend_path)?;
    assert!(info.has_endb && info.block_count > 0, "{prop}: invalid .blend");

    let up = farm_up(&sb_scan, "film", "lab", "render", 1, "60s", &[]);
    let up_json = ok_json(&up, prop);
    assert_eq!(up_json["created"], 1, "{prop}: {up_json}");
    assert_output_clean(&up, &[KEY, "bkt1_"], prop);
    let records = mock.create_records();
    assert_eq!(records.len(), 1);
    let first_token = records[0].token.clone();
    assert!(first_token.starts_with("bkt1_"), "{prop}");
    assert_live_pids_secret_free(&sb_scan, &mock, &[KEY, first_token.as_str()], prop);

    let out_dir = sb_scan.work_dir.join("cloud-frames");
    let out_dir_s = path_str(&out_dir);
    let render = sb_scan.ba_session(
        "film",
        &[
            "render.sequence",
            "--provider",
            "lab",
            "--preset",
            "render",
            "--count",
            "1",
            "--keep-warm",
            "60s",
            "--cloud-only",
            "--width",
            "128",
            "--height",
            "128",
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
    let render_json = ok_json(&render, prop);
    assert_eq!(
        render_json["frames_rendered"], 2,
        "{prop}: {render_json}"
    );
    assert_output_clean(&render, &[KEY, "bkt1_"], prop);
    for frame in [1u32, 2] {
        let img = read_image(&out_dir.join(format!("frame_{frame:04}.png")))?;
        assert_eq!((img.width, img.height), (128, 128), "{prop}: frame {frame}");
        assert!(
            img.mean_luma > 0.0 && img.non_black_frac > 0.0,
            "{prop}: frame {frame} blank"
        );
    }
    let records = mock.create_records();
    let tokens: Vec<String> = records.iter().map(|row| row.token.clone()).collect();
    let token_refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
    let mut live_secrets: Vec<&str> = vec![KEY];
    live_secrets.extend(token_refs.iter().copied());
    assert_live_pids_secret_free(&sb_scan, &mock, &live_secrets, prop);

    let down = farm_down(&sb_scan, "film", "lab");
    let down_json = ok_json(&down, prop);
    assert_eq!(down_json["instances"], json!([]), "{prop}");
    assert!(
        down_json["spent_micro"].as_u64().is_some_and(|spent| spent > 0),
        "{prop}: ledger did not settle spend"
    );
    assert_output_clean(&down, &[KEY, "bkt1_"], prop);
    wait_until(
        Duration::from_secs(20),
        Duration::from_millis(50),
        "cloud mock pods torn down and ledger empty",
        || {
            mock.live_worker_pods() == 0
                && mock.all_recorded_pids_dead()
                && read_ledger(&sb_scan, "lab")
                    .is_ok_and(|ledger| ledger["instances"] == json!([]))
        },
    )?;
    assert_eq!(mock.live_worker_pods(), 0, "{prop}");
    assert!(mock.all_recorded_pids_dead(), "{prop}");
    mock.assert_clean(prop);
    sb_scan.shutdown_session("film");

    let mut scan_needles: Vec<&[u8]> = vec![KEY.as_bytes(), b"bkt1_"];
    for token in &tokens {
        scan_needles.push(token.as_bytes());
    }
    scan_no_secret(
        &[sb_scan.root.as_path(), sb_scan.runtime_dir.as_path()],
        &scan_needles,
        &[],
        prop,
    );
    scan_no_secret(&[sb_scan.root.as_path()], &[KEY.as_bytes()], &[], prop);
    assert!(!file_contains(&blend_path, KEY.as_bytes()), "{prop}");
    assert_eq!(trap.request_count(), 0, "{prop}: trap hit at end");
    Ok(())
}

// ---------------------------------------------------------------------------
// P-BB-25D-05: paired Home cloud catalog never exposes key or env name
// ---------------------------------------------------------------------------

#[test]
fn p_bb_25d_05_paired_home_cloud_catalog_never_exposes_key() -> Result<()> {
    let prop = "P-BB-25D-05";
    let policy = json!({"loopback": true, "device": "CPU"});
    let home = FarmNode::with_policy(
        "t25d05-peer",
        "home",
        &policy,
        SandboxOpts {
            extra_env: vec![(KEY_ENV.to_owned(), PEER_KEY.to_owned())],
            timeout: Some(Duration::from_secs(90)),
            ..SandboxOpts::default()
        },
    )?;
    let worker = FarmNode::with_policy(
        "t25d05-peer",
        "w0",
        &policy,
        SandboxOpts {
            timeout: Some(Duration::from_secs(90)),
            ..SandboxOpts::default()
        },
    )?;
    let wid = worker.id()?;

    let add = home.sb.ba(&[
        "--session",
        "film",
        "farm",
        "provider",
        "add",
        "lab",
        "--builtin",
        "runpod",
        "--api-key-env",
        KEY_ENV,
        "--image",
        IMAGE,
        "--funding-project",
        "peer-isolated",
    ])?;
    assert_eq!(ok_json(&add, prop), json!({"installed": "lab"}));
    assert_output_clean(&add, &[PEER_KEY], prop);
    let home_provider = provider_file(&home.sb, "lab");
    assert_mode(&home_provider, 0o600, prop);
    let raw = fs::read_to_string(&home_provider)?;
    assert!(
        raw.contains(KEY_ENV) && !raw.contains(PEER_KEY),
        "{prop}: home provider file contract"
    );

    let host = host_ticket(&home, "film", &wid);
    host.assert_ok(prop);
    assert_output_clean(&host, &[PEER_KEY], prop);
    let (home_id, _invite_id, _expires) = parse_host_stderr(&host);
    assert!(is_lower_hex(&home_id, 64), "{prop}: home id {home_id}");
    let ticket = host.stdout.trim().to_owned();
    assert!(!ticket.is_empty(), "{prop}: empty worker host ticket");
    let join = join_stdin(&worker, &ticket);
    join.assert_ok(prop);
    assert_output_clean(&join, &[PEER_KEY], prop);
    home.wait_status(
        Duration::from_secs(30),
        "paired worker idle",
        |st| {
            farm_worker(st, &wid)
                .is_some_and(|w| w.get("state").and_then(Value::as_str) == Some("idle"))
        },
    )?;
    assert_eq!(home.stored_self_id().as_deref(), Some(home_id.as_str()), "{prop}");

    let worker_list_out = worker.sb.ba(&["--session", "film", "farm", "provider", "list"])?;
    let worker_list = ok_json(&worker_list_out, prop);
    assert_eq!(worker_list["installed"], json!([]), "{prop}");
    assert_eq!(worker_list["remote_home"], home_id, "{prop}");
    let remote = worker_list["remote"]
        .as_array()
        .expect("remote provider list");
    assert_eq!(remote.len(), 1, "{prop}: {worker_list}");
    let entry = &remote[0];
    assert_eq!(entry["provider"], "lab", "{prop}");
    assert_eq!(entry["source"], "home", "{prop}");
    assert_eq!(entry["home"], home_id, "{prop}");
    assert_eq!(entry["ready"], true, "{prop}");
    assert_eq!(entry["image"], IMAGE, "{prop}");
    assert!(entry.get("origin").is_none(), "{prop}");
    assert!(entry.get("api_key_env").is_none(), "{prop}");
    assert_output_clean(
        &worker_list_out,
        &[PEER_KEY, KEY_ENV, "api_key_env", "bkt1_", "X-Backend-Url"],
        prop,
    );

    let worker_show_out = worker.sb.ba(&[
        "--session",
        "film",
        "farm",
        "provider",
        "show",
        "lab",
    ])?;
    let worker_show = ok_json(&worker_show_out, prop);
    assert_eq!(worker_show["provider"], "lab", "{prop}");
    assert_eq!(worker_show["source"], "home", "{prop}");
    assert_eq!(worker_show["home"], home_id, "{prop}");
    assert_eq!(worker_show["ready"], true, "{prop}");
    assert_eq!(worker_show["image"], IMAGE, "{prop}");
    assert!(worker_show.get("origin").is_none(), "{prop}");
    assert!(worker_show.get("api_key_env").is_none(), "{prop}");
    assert_output_clean(
        &worker_show_out,
        &[PEER_KEY, KEY_ENV, "api_key_env", "bkt1_", "X-Backend-Url"],
        prop,
    );

    let remote_out = worker.sb.ba(&[
        "--session",
        "film",
        "farm",
        "provider",
        "list",
        "--remote",
    ])?;
    let remote_list = ok_json(&remote_out, prop);
    assert_eq!(remote_list["home"], home_id, "{prop}");
    let remote_rows = remote_list["remote"]
        .as_array()
        .expect("remote list rows");
    assert_eq!(remote_rows.len(), 1, "{prop}");
    assert_eq!(remote_rows[0]["provider"], "lab", "{prop}");
    assert_eq!(remote_rows[0]["source"], "home", "{prop}");
    assert_eq!(remote_rows[0]["ready"], true, "{prop}");
    assert_output_clean(
        &remote_out,
        &[PEER_KEY, KEY_ENV, "api_key_env", "bkt1_", "X-Backend-Url"],
        prop,
    );

    let home_show_out = home.sb.ba(&[
        "--session",
        "film",
        "farm",
        "provider",
        "show",
        "lab",
    ])?;
    let home_show = ok_json(&home_show_out, prop);
    assert!(home_show.get("api_key_env").is_none(), "{prop}");
    assert!(!home_show.to_string().contains(PEER_KEY), "{prop}");
    assert_output_clean(&home_show_out, &[PEER_KEY], prop);
    assert!(
        !worker.sb.config_home.join("baku/farm/providers/lab.json").exists(),
        "{prop}: worker materialized a local provider config"
    );

    scan_no_secret(
        &[
            worker.sb.config_home.as_path(),
            worker.sb.state_dir.as_path(),
            worker.sb.runtime_dir.as_path(),
            worker.sb.logs_dir.as_path(),
            worker.sb.work_dir.as_path(),
            worker.sb.root.as_path(),
        ],
        &[
            PEER_KEY.as_bytes(),
            KEY_ENV.as_bytes(),
            b"api_key_env".as_slice(),
        ],
        &[],
        prop,
    );
    scan_no_secret(
        &[home.sb.root.as_path(), home.sb.runtime_dir.as_path()],
        &[PEER_KEY.as_bytes()],
        &[],
        prop,
    );
    Ok(())
}
