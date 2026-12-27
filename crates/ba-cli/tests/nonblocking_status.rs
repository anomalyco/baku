//! Regression tests for non-blocking `ba --session <name> status` (< 200 ms)
//! during an active foreground `render.sequence` and for the short-job
//! upload-ETA pre-flight guard before paid cloud GPU provisioning.

use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output, Stdio},
    thread,
    time::{Duration, Instant},
};

const SLOW_FAKE_WORKER_SRC: &str = r#"
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::time::Duration;

fn num_after(line: &str, key: &str) -> u64 {
    let start = line.find(key).expect("missing key") + key.len();
    let rest = line[start..].trim_start();
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..end].parse().expect("invalid integer")
}

fn samples_after(line: &str) -> Vec<u32> {
    let key = "\"progressive_samples\":";
    let start = line.find(key).expect("missing progressive_samples") + key.len();
    let open = line[start..].find('[').expect("missing '['") + start + 1;
    let close = line[open..].find(']').expect("missing ']'") + open;
    line[open..close]
        .split(',')
        .map(|s| s.trim().parse().expect("invalid sample"))
        .collect()
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn main() {
    if std::env::args().any(|a| a == "--version" || a == "--features") {
        println!("ba-cycles-worker 0.7.5\nfeatures=aovs,bake,serve");
        return;
    }
    let delay_ms: u64 = std::env::var("FAKE_RENDER_DELAY_MS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(550);
    let arm_file = std::env::var_os("FAKE_RENDER_ARM_FILE").map(std::path::PathBuf::from);
    let marker = std::env::var_os("FAKE_RENDER_STARTED_FILE").map(std::path::PathBuf::from);
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    let mut seq = 0u64;
    let mut last_files: Vec<std::path::PathBuf> = Vec::new();
    for line in BufReader::new(stdin.lock()).lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        let armed = arm_file.as_ref().is_none_or(|p| p.exists());
        if armed {
            if let Some(m) = &marker {
                let _ = std::fs::write(m, b"started");
            }
            std::thread::sleep(Duration::from_millis(delay_ms));
        }
        for old in last_files.drain(..) {
            let _ = std::fs::remove_file(old);
        }
        let rev = num_after(&line, "\"revision\":");
        let w = num_after(&line, "\"width\":") as u32;
        let h = num_after(&line, "\"height\":") as u32;
        let milestones = samples_after(&line);
        let final_spp = *milestones.last().expect("empty progressive_samples");
        for spp in milestones {
            seq += 1;
            let denoised = u32::from(spp != final_spp);
            let elapsed_ms = delay_ms as f64;
            let shm = std::env::temp_dir()
                .join(format!("ba-fake-slow-{}-{seq}.bin", std::process::id()));
            let pixels = (w as usize) * (h as usize);
            let mut buf = Vec::with_capacity(64 + pixels * 20);
            buf.extend_from_slice(&seq.to_le_bytes());
            buf.extend_from_slice(&rev.to_le_bytes());
            buf.extend_from_slice(&spp.to_le_bytes());
            buf.extend_from_slice(&w.to_le_bytes());
            buf.extend_from_slice(&h.to_le_bytes());
            buf.extend_from_slice(&denoised.to_le_bytes());
            buf.extend_from_slice(&elapsed_ms.to_le_bytes());
            buf.extend_from_slice(&[0u8; 24]);
            for _ in 0..pixels {
                buf.extend_from_slice(&[90, 120, 160, 255]);
            }
            for _ in 0..pixels {
                for f in [0.3f32, 0.4f32, 0.6f32, 1.0f32] {
                    buf.extend_from_slice(&f.to_le_bytes());
                }
            }
            File::create(&shm)
                .and_then(|mut f| f.write_all(&buf))
                .expect("write shm frame");
            let shm_str = json_escape(&shm.to_string_lossy());
            writeln!(
                stdout,
                "{{\"frame_seq\":{seq},\"revision\":{rev},\"samples_done\":{spp},\"width\":{w},\"height\":{h},\"denoised\":{},\"elapsed_ms\":{elapsed_ms},\"shm_path\":\"{shm_str}\",\"meshes\":0,\"shaders\":0,\"objects\":0,\"camera\":0}}",
                denoised != 0
            )
            .expect("write notification");
            stdout.flush().expect("flush notification");
            last_files.push(shm);
        }
    }
    for old in last_files {
        let _ = std::fs::remove_file(old);
    }
}
"#;

fn build_slow_worker(dir: &Path) -> PathBuf {
    let src = dir.join("slow_worker.rs");
    let bin = dir.join(format!("ba-cycles-worker{}", std::env::consts::EXE_SUFFIX));
    fs::write(&src, SLOW_FAKE_WORKER_SRC).unwrap();
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let out = Command::new(rustc)
        .arg(&src)
        .arg("-O")
        .arg("-o")
        .arg(&bin)
        .output()
        .expect("compile slow fake worker");
    assert!(
        out.status.success(),
        "rustc failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    bin
}

fn ba_bin() -> PathBuf {
    std::env::var_os("BAKU_TEST_BA_BIN")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("BAKU_BIN").filter(|v| !v.is_empty()))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_ba")))
}

fn find_daemon_beside_ba() -> Option<PathBuf> {
    if let Some(bin) = std::env::var_os("BAKU_TEST_DAEMON_BIN")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("BAKU_DAEMON_BIN").filter(|v| !v.is_empty()))
        .map(PathBuf::from)
    {
        return bin.is_file().then_some(bin);
    }
    let ba = ba_bin();
    let name = format!("ba-daemon{}", std::env::consts::EXE_SUFFIX);
    let dir = ba.parent()?;
    let candidate = dir.join(&name);
    if candidate.is_file() {
        return Some(candidate);
    }
    let parent = dir.parent()?.join(&name);
    parent.is_file().then_some(parent)
}

fn parse_ok(out: Output) -> Value {
    assert!(
        out.status.success(),
        "ba failed ({:?}):\nstdout: {}\nstderr: {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).expect("valid JSON output")
}

#[test]
fn status_returns_under_200ms_during_active_foreground_render() {
    let worker_dir = tempfile::tempdir().unwrap();
    let worker = build_slow_worker(worker_dir.path());
    let daemon_bin = find_daemon_beside_ba();

    let mut modes = vec![false];
    if daemon_bin.is_some() {
        modes.push(true);
    }

    for use_daemon in modes {
        let root = tempfile::Builder::new().prefix("ba-st-").tempdir().unwrap();
        let rt = root.path().join("rt");
        let cfg_dir = root.path().join("cfg");
        fs::create_dir_all(&rt).unwrap();
        fs::create_dir_all(&cfg_dir).unwrap();
        let cfg_file = cfg_dir.join("config.json");
        fs::write(&cfg_file, r#"{"gpu":false,"tasks":false,"farm":false}"#).unwrap();
        let session = if use_daemon { "fg-daemon" } else { "fg-core" };
        let arm = root.path().join("render-armed.flag");
        let marker = root.path().join("render-started.flag");

        let mk_cmd = || {
            let mut cmd = Command::new(ba_bin());
            cmd.env_remove("BA_NATIVE")
                .env_remove("BA_DAEMON")
                .env_remove("BAKU_SOCKET")
                .env("BAKU_RUNTIME_DIR", &rt)
                .env("BAKU_CONFIG", &cfg_file)
                .env("BAKU_GPU", "0")
                .env("BA_CYCLES_WORKER", &worker)
                .env("FAKE_RENDER_DELAY_MS", "600")
                .env("FAKE_RENDER_ARM_FILE", &arm)
                .env("FAKE_RENDER_STARTED_FILE", &marker);
            if let Some(d) = &daemon_bin {
                cmd.env("BAKU_DAEMON_BIN", d);
            }
            cmd
        };

        let mut init_args = vec!["--session", session];
        if use_daemon {
            init_args.push("--daemon");
        }
        init_args.extend(["session.reset", "--width", "32", "--height", "32"]);
        parse_ok(mk_cmd().args(&init_args).output().unwrap());

        let setup_code = r#"
            const sc = C.scene;
            sc.render.engine = "CYCLES";
            sc.cycles.device = "CPU";
            sc.cycles.use_denoising = false;
            const cam = D.objects.new("Cam", D.cameras.new("Cam"));
            sc.collection.objects.link(cam);
            cam.location = [4, -4, 3];
            cam.rotation_euler = Vector([0, 0, 0]).sub(cam.location).to_track_quat("-Z", "Y").to_euler();
            sc.camera = cam;
            await bpy.ops.mesh.primitive_cube_add({size: 1.4});
            const l = D.objects.new("Key", D.lights.new("Key", "POINT"));
            sc.collection.objects.link(l);
            l.data.energy = 800;
            l.location = [3, -2, 4];
            return true;
        "#;
        let mut script_args = vec!["--session", session];
        if use_daemon {
            script_args.push("--daemon");
        }
        script_args.extend(["script.run", "--code", setup_code]);
        parse_ok(mk_cmd().args(&script_args).output().unwrap());

        let warm = parse_ok(
            mk_cmd()
                .args(["--session", session, "status"])
                .output()
                .unwrap(),
        );
        assert_eq!(warm["session_id"], session);

        fs::write(&arm, b"1").unwrap();
        let out_dir = root.path().join("frames");
        let out_str = out_dir.to_string_lossy().into_owned();
        let mut render_cmd = mk_cmd();
        render_cmd.args(["--session", session]);
        if use_daemon {
            render_cmd.arg("--daemon");
        }
        render_cmd
            .args([
                "render.sequence",
                "--frame_start",
                "1",
                "--frame_end",
                "3",
                "--samples",
                "1",
                "--device",
                "CPU",
                "--out_dir",
                &out_str,
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let render_child = render_cmd.spawn().expect("spawn foreground render.sequence");

        let wait_start = Instant::now();
        while !marker.exists() {
            assert!(
                wait_start.elapsed() < Duration::from_secs(10),
                "foreground render never started (use_daemon={use_daemon})"
            );
            thread::sleep(Duration::from_millis(15));
        }

        let probe_start = Instant::now();
        let status_out = mk_cmd()
            .args(["--session", session, "status"])
            .output()
            .expect("run status during foreground render");
        let probe_ms = probe_start.elapsed().as_millis();
        let status_json = parse_ok(status_out);

        let render_done = render_child.wait_with_output().expect("wait foreground render");
        let render_json = parse_ok(render_done);
        assert_eq!(render_json["frames_rendered"], 3);

        assert!(
            probe_ms < 200,
            "use_daemon={use_daemon}: ba --session {session} status took {probe_ms} ms (>= 200 ms budget)! status={status_json}"
        );
        assert_eq!(status_json["session_id"], session);
        assert!(status_json["entities"].as_u64().unwrap_or(0) >= 3, "{status_json}");
        assert_eq!(status_json["running"]["command"], "render.sequence", "{status_json}");

        if use_daemon {
            let _ = mk_cmd()
                .args(["--session", session, "--no-start", "session.shutdown"])
                .output();
        }
    }
}

#[cfg(all(feature = "farm", feature = "test-hooks"))]
#[test]
fn short_job_upload_eta_preflight_guards_before_paid_cloud_post() {
    use std::{
        net::TcpListener,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
    };
    let Some(daemon_bin) = find_daemon_beside_ba() else {
        eprintln!("skipping: ba-daemon binary not built alongside ba");
        return;
    };
    let root = tempfile::Builder::new().prefix("ba-eta-").tempdir().unwrap();
    let rt = root.path().join("rt");
    let state_dir = root.path().join("state");
    let cfg_dir = root.path().join("cfg");
    fs::create_dir_all(&rt).unwrap();
    fs::create_dir_all(&state_dir).unwrap();
    fs::create_dir_all(&cfg_dir).unwrap();
    let cfg_file = cfg_dir.join("config.json");
    fs::write(&cfg_file, r#"{"gpu":false,"tasks":false,"farm":true}"#).unwrap();
    fs::write(
        cfg_dir.join("farm-policy.json"),
        r#"{"loopback":true,"relay":false}"#,
    )
    .unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let addr = listener.local_addr().unwrap();
    let http_hits = Arc::new(AtomicUsize::new(0));
    let hits_bg = http_hits.clone();
    let stop_spy = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop_bg = stop_spy.clone();
    let spy = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            if let Ok((stream, _)) = listener.accept() {
                hits_bg.fetch_add(1, Ordering::SeqCst);
                drop(stream);
            } else {
                thread::sleep(Duration::from_millis(10));
            }
        }
    });

    let mk_ba = || {
        let mut cmd = Command::new(ba_bin());
        cmd.env_remove("BA_NATIVE")
            .env_remove("BAKU_SOCKET")
            .env("BAKU_RUNTIME_DIR", &rt)
            .env("BAKU_STATE_DIR", &state_dir)
            .env("BAKU_CONFIG_DIR", &cfg_dir)
            .env("XDG_CONFIG_HOME", &cfg_dir)
            .env("BAKU_CONFIG", &cfg_file)
            .env("BAKU_DAEMON_BIN", &daemon_bin)
            .env("BAKU_GPU", "0")
            .env("BAKU_MOCK_API_KEY", "test_secret_key_12345")
            .env("BAKU_FARM_MOCK_HTTP", addr.to_string())
            .env("BAKU_CLOUD_UPLINK_MBPS", "0.1");
        cmd
    };

    let image = format!("example.org/team/worker@sha256:{}", "a".repeat(64));
    parse_ok(
        mk_ba()
            .args([
                "--session",
                "eta-shot",
                "farm",
                "provider",
                "add",
                "lab",
                "--builtin",
                "runpod",
                "--api-key-env",
                "BAKU_MOCK_API_KEY",
                "--image",
                &image,
                "--funding-project",
                "eta-test",
                "--funding-cap-usd",
                "25",
                "--sandbox-ready",
            ])
            .output()
            .unwrap(),
    );

    parse_ok(
        mk_ba()
            .args([
                "--session",
                "eta-shot",
                "--daemon",
                "session.reset",
                "--width",
                "256",
                "--height",
                "256",
            ])
            .output()
            .unwrap(),
    );
    let scene_code = r#"
        const sc = C.scene;
        sc.render.engine = "CYCLES";
        sc.cycles.device = "CPU";
        sc.cycles.use_denoising = false;
        const cam = D.objects.new("Cam", D.cameras.new("Cam"));
        sc.collection.objects.link(cam);
        cam.location = [4, -4, 3];
        cam.rotation_euler = Vector([0, 0, 0]).sub(cam.location).to_track_quat("-Z", "Y").to_euler();
        sc.camera = cam;
        await bpy.ops.mesh.primitive_cube_add({size: 1.4});
        const l = D.objects.new("Key", D.lights.new("Key", "POINT"));
        sc.collection.objects.link(l);
        l.data.energy = 800;
        l.location = [3, -2, 4];
        return true;
    "#;
    parse_ok(
        mk_ba()
            .args([
                "--session",
                "eta-shot",
                "--daemon",
                "script.run",
                "--code",
                scene_code,
            ])
            .output()
            .unwrap(),
    );

    let out_dir = root.path().join("out");
    let guarded = mk_ba()
        .args([
            "--session",
            "eta-shot",
            "render.sequence",
            "--provider",
            "lab",
            "--preset",
            "rtx5090",
            "--count",
            "2",
            "--frame_start",
            "1",
            "--frame_end",
            "2",
            "--samples",
            "1",
            "--out_dir",
            &out_dir.to_string_lossy(),
        ])
        .output()
        .unwrap();
    assert!(
        !guarded.status.success(),
        "short job should be guarded before paid cloud POST"
    );
    assert_eq!(
        http_hits.load(Ordering::SeqCst),
        0,
        "zero paid HTTP calls may fire when upload_slower_than_local triggers"
    );
    let text = if guarded.stdout.is_empty() {
        &guarded.stderr
    } else {
        &guarded.stdout
    };
    let err_json: Value = serde_json::from_slice(text).expect("structured JSON error");
    assert_eq!(err_json["error"]["code"], "INVALID_STATE", "{err_json}");
    assert_eq!(
        err_json["error"]["details"]["reason"],
        "upload_slower_than_local",
        "{err_json}"
    );
    let up_s = err_json["error"]["details"]["estimated_upload_s"]
        .as_f64()
        .unwrap();
    let loc_s = err_json["error"]["details"]["estimated_local_render_s"]
        .as_f64()
        .unwrap();
    assert!(up_s > loc_s, "expected upload_s ({up_s}) > local_s ({loc_s})");
    let hint = err_json["error"]["fix_hint"].as_str().unwrap_or("");
    assert!(
        hint.contains("--cloud-only") && hint.contains("--force-cloud"),
        "{err_json}"
    );

    let dry = parse_ok(
        mk_ba()
            .args([
                "--session",
                "eta-shot",
                "render.sequence",
                "--provider",
                "lab",
                "--preset",
                "rtx5090",
                "--count",
                "2",
                "--cloud-only",
                "--cloud-region",
                "EU",
                "--cloud-volume",
                "vol_eu_1",
                "--dry-run",
                "--out_dir",
                &out_dir.to_string_lossy(),
            ])
            .output()
            .unwrap(),
    );
    assert_eq!(dry["dry_run"], true);
    assert_eq!(dry["region"], "EU");
    assert_eq!(dry["volume_id"], "vol_eu_1");
    assert_eq!(dry["volume_mount"], "/runpod-volume");

    let _ = mk_ba()
        .args(["--session", "eta-shot", "--no-start", "session.shutdown"])
        .output();
    stop_spy.store(true, Ordering::Relaxed);
    let _ = spy.join();
}

#[test]
fn plain_status_reports_farm_tasks_and_gpu_when_default_is_absent_or_evicted() {
    let tmp = tempfile::Builder::new()
        .prefix("ba-st-off-")
        .tempdir()
        .unwrap();
    let rt = tmp.path().join("rt");
    let state_dir = tmp.path().join("state");
    let cfg_dir = tmp.path().join("cfg");
    fs::create_dir_all(&rt).unwrap();
    fs::create_dir_all(&state_dir).unwrap();
    fs::create_dir_all(&cfg_dir).unwrap();
    let cfg_path = cfg_dir.join("config.json");
    fs::write(&cfg_path, r#"{"tasks":true,"farm":true,"gpu_slots":2}"#).unwrap();

    #[cfg(feature = "farm")]
    let worker_id = "a".repeat(64);
    #[cfg(feature = "farm")]
    ba_supervisor::farm::publish(
        &rt,
        &serde_json::json!({
            "role": "home",
            "epoch": 2,
            "workers": [
                {"id": "home", "role": "home", "state": "idle", "cycles": "GPU", "leased": []},
                {"id": worker_id, "role": "lan", "state": "idle", "cycles": "GPU", "leased": []}
            ],
            "jobs": []
        }),
    )
    .unwrap();

    let mk_ba = || {
        let mut cmd = Command::new(ba_bin());
        cmd.env("BAKU_RUNTIME_DIR", &rt)
            .env("BAKU_STATE_DIR", &state_dir)
            .env("BAKU_CONFIG", &cfg_path)
            .env("XDG_CONFIG_HOME", &cfg_dir)
            .env_remove("BAKU_SESSION")
            .env_remove("BAKU_TASKS");
        cmd
    };

    // Seed one open task on the runtime board so we verify live task output.
    let added = parse_ok(
        mk_ba()
            .args(["task", "add", "render-shot", "--as", "lead"])
            .output()
            .unwrap(),
    );
    assert!(added.get("id").is_some(), "{added}");

    // 1. Plain `ba status` with no `default` session returns `state: "absent"` plus live
    //    farm, tasks, and gpu fields without spawning a daemon.
    let absent = parse_ok(mk_ba().arg("status").output().unwrap());
    assert_eq!(absent["session_id"], "default", "{absent}");
    assert_eq!(absent["state"], "absent", "{absent}");
    assert_eq!(absent["running"], false, "{absent}");
    assert!(
        absent["note"].as_str().is_some_and(|s| !s.is_empty()),
        "{absent}"
    );
    assert_eq!(absent["tasks"].as_array().map(Vec::len), Some(1), "{absent}");
    assert_eq!(
        absent["gpu"]["slots"].as_array().map(Vec::len),
        Some(2),
        "{absent}"
    );
    assert_eq!(absent["gpu"]["queued"], 0, "{absent}");
    #[cfg(feature = "farm")]
    {
        assert_eq!(absent["farm"]["role"], "home", "{absent}");
        assert_eq!(absent["farm"]["workers"][1]["id"], worker_id, "{absent}");
    }
    assert!(!ba_supervisor::logical::is_running(&rt, "default"));

    // 2. Evicted `default` session (retention expired) returns `state: "evicted"` with the
    //    exact expiry note and live farm/tasks/gpu fields, without clearing the tombstone.
    let logical_default = rt.join("sessions").join("logical").join("default");
    fs::create_dir_all(&logical_default).unwrap();
    let expired_path = logical_default.join("expired.json");
    fs::write(
        &expired_path,
        r#"{"reason":"retention expired","generation":1,"at":1}"#,
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&logical_default, fs::Permissions::from_mode(0o700)).unwrap();
        fs::set_permissions(&expired_path, fs::Permissions::from_mode(0o600)).unwrap();
    }
    let expected_note = ba_supervisor::parking::expiry(&rt, "default")
        .unwrap()
        .expect("expiry tombstone present");

    let evicted = parse_ok(mk_ba().arg("status").output().unwrap());
    assert_eq!(evicted["session_id"], "default", "{evicted}");
    assert_eq!(evicted["state"], "evicted", "{evicted}");
    assert_eq!(evicted["running"], false, "{evicted}");
    assert_eq!(evicted["note"], expected_note, "{evicted}");
    assert_eq!(evicted["warnings"], serde_json::json!([expected_note]), "{evicted}");
    assert_eq!(evicted["tasks"].as_array().map(Vec::len), Some(1), "{evicted}");
    assert_eq!(
        evicted["gpu"]["slots"].as_array().map(Vec::len),
        Some(2),
        "{evicted}"
    );
    #[cfg(feature = "farm")]
    assert_eq!(evicted["farm"]["workers"][1]["id"], worker_id, "{evicted}");
    assert_eq!(
        ba_supervisor::parking::expiry(&rt, "default").unwrap().as_deref(),
        Some(expected_note.as_str()),
        "read-only status must not acknowledge or delete expired.json"
    );
    assert!(!ba_supervisor::logical::is_running(&rt, "default"));

    // Explicit `--session default status` on an evicted session is also read-only.
    let evicted_explicit = parse_ok(
        mk_ba()
            .args(["--session", "default", "status"])
            .output()
            .unwrap(),
    );
    assert_eq!(evicted_explicit["state"], "evicted", "{evicted_explicit}");

    // 3. Explicit `--session` for a nonexistent (never parked, never evicted) session
    //    still fails with NOT_FOUND without starting a daemon.
    let missing = mk_ba()
        .args(["--session", "does-not-exist", "status"])
        .output()
        .unwrap();
    assert!(!missing.status.success());
    let err_bytes = if missing.stdout.is_empty() {
        &missing.stderr
    } else {
        &missing.stdout
    };
    let err: Value = serde_json::from_slice(err_bytes).expect("structured error");
    assert_eq!(err["error"]["code"], "NOT_FOUND", "{err}");
    assert!(!ba_supervisor::logical::is_running(&rt, "does-not-exist"));
}