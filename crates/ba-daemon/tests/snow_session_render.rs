//! End-to-end test proving a Blood script calling `s.snow(...)` (without `cache`
//! and without `snow_materialize`) persists and renders solved, deforming snow
//! across subsequent `render.frame`, `render.contact_sheet`, and `session.save`
//! -> fresh-session reopen, and fails loudly when a `.bsnow` frame is missing.

use ba_supervisor::ba_protocol::BaConfig;
use ba_supervisor::{DaemonLauncher, SessionClient, SessionManager};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

mod common;

struct Tmp(PathBuf);

impl Tmp {
    fn new(tag: &str) -> Self {
        Self(common::root(tag))
    }
}

impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct Cleanup(SessionManager);

impl Drop for Cleanup {
    fn drop(&mut self) {
        for name in ["snow-s1", "snow-s2", "snow-bare"] {
            let _ = self.0.stop(name);
        }
        for record in self.0.list_records() {
            let _ = self.0.stop(&record.session_id);
        }
    }
}

fn repo_blood_sdk() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("bindings/blood")
        .canonicalize()
        .expect("canonicalize bindings/blood")
}

fn make_manager(root: &Path) -> SessionManager {
    let prefix = root.join("slots").join("gpu-slot");
    let config_file = root.join("config.json");
    std::fs::write(
        &config_file,
        json!({
            "gpu": false,
            "gpu_slots": 2,
            "gpu_min_free_mib": 0,
            "gpu_slot_prefix": prefix.display().to_string(),
            "idle_shutdown_secs": 300,
        })
        .to_string(),
    )
    .unwrap();
    let base = BaConfig {
        cache_dir: Some(root.join("cache")),
        idle_shutdown_secs: 300,
        gpu_slot_prefix: Some(prefix.clone()),
        ..Default::default()
    };
    let mut manager = SessionManager::new(Some(root.join("rt")), base);
    let sdk = repo_blood_sdk();
    let launcher = DaemonLauncher::new(common::daemon_bin())
        .env("BAKU_CONFIG", config_file.as_os_str())
        .env("BAKU_BLOOD_SDK", sdk.as_os_str())
        .env("BAKU_GPU_SLOT_PREFIX", prefix.as_os_str())
        .env("BAKU_GPU_SLOTS", "2")
        .env("BAKU_GPU_MIN_FREE_MIB", "0")
        .env("HOME", root.join("home").as_os_str())
        .env("XDG_CACHE_HOME", root.join("cache").as_os_str());
    manager.set_daemon_launcher(launcher);
    manager.set_init_gpu(false);
    manager
}

fn call(client: &SessionClient, cmd: &str, params: Value) -> Value {
    client
        .call(cmd, params.clone())
        .unwrap_or_else(|e| panic!("{cmd} {params}: {e}"))
}

fn mean_luma(path: &Path) -> f64 {
    let img = image::open(path)
        .unwrap_or_else(|e| panic!("open {}: {e}", path.display()))
        .to_rgba8();
    let mut sum = 0.0f64;
    let mut count = 0u64;
    for p in img.pixels() {
        sum += 0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2]);
        count += 1;
    }
    sum / count.max(1) as f64
}

fn mean_abs_diff(a: &Path, b: &Path) -> f64 {
    let ia = image::open(a).unwrap().to_rgba8();
    let ib = image::open(b).unwrap().to_rgba8();
    assert_eq!(ia.dimensions(), ib.dimensions());
    let mut sum = 0.0f64;
    let mut count = 0u64;
    for (pa, pb) in ia.pixels().zip(ib.pixels()) {
        for c in 0..3 {
            sum += (f64::from(pa[c]) - f64::from(pb[c])).abs();
        }
        count += 3;
    }
    sum / count.max(1) as f64
}

#[test]
fn blood_snow_renders_across_session_frames_and_reopen_without_materialize() {
    let tmp = Tmp::new("snow-e2e");
    let root = tmp.0.canonicalize().unwrap();
    std::fs::create_dir_all(root.join("home")).unwrap();

    std::fs::create_dir_all(root.join("scripts/snow")).unwrap();
    std::fs::create_dir_all(root.join("scripts/bare")).unwrap();
    let snow_script = root.join("scripts/snow/main.blood");
    std::fs::write(
        &snow_script,
        r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.fps(24u32)?
    s.sky(0.01, 0.01, 0.02)?
    let dark = s.material("DarkFloor", baku.pbr(0.01, 0.01, 0.01, 0.0, 0.95))?
    let _ = s.box("Floor", 4.0, 4.0, 0.1)?.at(0.0, 0.0, -0.05)?.mat(dark)?
    let _ = s.light(baku.area(250.0, 1.5).at(0.0, -1.2, 2.2).look_at(0.0, 0.0, 0.35))?
    let _ = s.snow(baku.Snow {
        materials: [baku.snow_powder()],
        cell: 0.05,
        min: [-0.9, -0.6, -0.05],
        max: [0.9, 0.6, 1.2],
        last_frame: 4u32,
        solids: [baku.SnowSolid.plane_z(0.0).with_grip(0.6, 200.0)],
        volumes: [baku.SnowVolume.ball([-0.30, 0.0, 0.65], 0.28).velocity([3.2, 0.0, -2.5]).rest(false)],
        couple_liquid: false,
    })?
    s.shot(baku.Shot {
        frame: 0,
        name: "Main",
        camera: baku.camera(35.0).at(0.0, -2.0, 0.55).look_at(0.0, 0.0, 0.35),
    })?
}
"#,
    )
    .unwrap();

    let bare_script = root.join("scripts/bare/main.blood");
    std::fs::write(
        &bare_script,
        r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.fps(24u32)?
    s.sky(0.01, 0.01, 0.02)?
    let dark = s.material("DarkFloor", baku.pbr(0.01, 0.01, 0.01, 0.0, 0.95))?
    let _ = s.box("Floor", 4.0, 4.0, 0.1)?.at(0.0, 0.0, -0.05)?.mat(dark)?
    let _ = s.light(baku.area(250.0, 1.5).at(0.0, -1.2, 2.2).look_at(0.0, 0.0, 0.35))?
    s.shot(baku.Shot {
        frame: 0,
        name: "Main",
        camera: baku.camera(35.0).at(0.0, -2.0, 0.55).look_at(0.0, 0.0, 0.35),
    })?
}
"#,
    )
    .unwrap();

    let manager = make_manager(&root);
    let _cleanup = Cleanup(manager.clone());

    // 1. Run Blood script with s.snow() (no cache, no snow_materialize, no in-script render).
    let s1 = manager.ensure_running("snow-s1").unwrap();
    let run_res = call(&s1, "program.run", json!({ "path": snow_script }));
    assert_eq!(run_res["qa"]["snow_sources"], 1, "program.run: {run_res}");

    // 2. Render frames 0 and 4 via session render.frame.
    let f0_png = root.join("f0.png");
    let f4_png = root.join("f4.png");
    for (frame, out) in [(0, &f0_png), (4, &f4_png)] {
        call(
            &s1,
            "render.frame",
            json!({
                "frame": frame,
                "engine": "CYCLES",
                "device": "CPU",
                "samples": 8,
                "width": 96,
                "height": 72,
                "attach": "none",
                "path": out,
            }),
        );
        assert!(out.is_file(), "missing {}", out.display());
    }

    // 3. Render a contact sheet across frames [0, 2, 4].
    let sheet_png = root.join("sheet.png");
    call(
        &s1,
        "render.contact_sheet",
        json!({
            "frames": [0, 2, 4],
            "cols": 3,
            "tile_width": 64,
            "tile_height": 48,
            "preset": "scene",
            "device": "CPU",
            "samples": 4,
            "path": sheet_png,
        }),
    );
    assert!(sheet_png.is_file(), "missing contact sheet");

    // 4. Render bare baseline (identical scene without s.snow()).
    let bare = manager.ensure_running("snow-bare").unwrap();
    call(&bare, "program.run", json!({ "path": bare_script }));
    let bare_png = root.join("bare.png");
    call(
        &bare,
        "render.frame",
        json!({
            "frame": 0,
            "engine": "CYCLES",
            "device": "CPU",
            "samples": 8,
            "width": 96,
            "height": 72,
            "attach": "none",
            "path": bare_png,
        }),
    );
    let _ = manager.stop("snow-bare");

    let luma_bare = mean_luma(&bare_png);
    let luma_f0 = mean_luma(&f0_png);
    let luma_f4 = mean_luma(&f4_png);
    let diff_0_bare = mean_abs_diff(&f0_png, &bare_png);
    let diff_4_bare = mean_abs_diff(&f4_png, &bare_png);
    let diff_0_4 = mean_abs_diff(&f0_png, &f4_png);
    eprintln!(
        "[snow-e2e] luma: bare={luma_bare:.2} f0={luma_f0:.2} f4={luma_f4:.2} | diff: 0-bare={diff_0_bare:.2} 4-bare={diff_4_bare:.2} 0-4={diff_0_4:.2}"
    );
    assert!(
        luma_f0 > luma_bare + 5.0 && diff_0_bare > 5.0,
        "frame 0 must visibly render solved snow: f0={luma_f0:.2}, bare={luma_bare:.2}, diff={diff_0_bare:.2}"
    );
    assert!(
        luma_f4 > luma_bare + 5.0 && diff_4_bare > 5.0,
        "frame 4 must visibly render solved snow: f4={luma_f4:.2}, bare={luma_bare:.2}, diff={diff_4_bare:.2}"
    );
    assert!(
        diff_0_4 > 3.0,
        "snow must move/deform between frame 0 and frame 4: diff_0_4={diff_0_4:.2}"
    );

    // 5. Save .blend and stop session 1; verify blendcache_shot/snow exists and
    //    the session-owned temporary sim-cache directory is cleaned up.
    let saved_blend = root.join("shot.blend");
    call(&s1, "session.save", json!({ "path": saved_blend }));
    let s1_pid = s1.ping().unwrap()["pid"].as_u64().unwrap() as u32;
    manager.stop("snow-s1").unwrap();
    assert!(
        common::wait_for(std::time::Duration::from_secs(10), || {
            common::process_gone(s1_pid)
        }),
        "snow-s1 did not exit cleanly"
    );
    let blendcache_snow = root.join("blendcache_shot").join("snow");
    assert!(
        blendcache_snow.is_dir(),
        "session.save must create {}",
        blendcache_snow.display()
    );
    let sessions_dir = root.join("cache").join("sim-cache").join("sessions");
    if sessions_dir.is_dir() {
        let remaining: Vec<_> = std::fs::read_dir(&sessions_dir)
            .unwrap()
            .filter_map(Result::ok)
            .map(|e| e.path())
            .collect();
        assert!(
            remaining.is_empty(),
            "session-owned auto snow cache was not cleaned up: {remaining:?}"
        );
    }

    // 6. Reopen in a fresh session and verify frames 0 and 4 still render the solved snow.
    let s2 = manager.ensure_running("snow-s2").unwrap();
    call(&s2, "session.open", json!({ "path": saved_blend }));
    let r0_png = root.join("reopen_f0.png");
    let r4_png = root.join("reopen_f4.png");
    for (frame, out) in [(0, &r0_png), (4, &r4_png)] {
        call(
            &s2,
            "render.frame",
            json!({
                "frame": frame,
                "engine": "CYCLES",
                "device": "CPU",
                "samples": 8,
                "width": 96,
                "height": 72,
                "attach": "none",
                "path": out,
            }),
        );
    }
    let luma_r0 = mean_luma(&r0_png);
    let luma_r4 = mean_luma(&r4_png);
    let diff_r0_f0 = mean_abs_diff(&r0_png, &f0_png);
    let diff_r4_f4 = mean_abs_diff(&r4_png, &f4_png);
    eprintln!(
        "[snow-e2e] reopen luma: r0={luma_r0:.2} r4={luma_r4:.2} | diff: r0-f0={diff_r0_f0:.2} r4-f4={diff_r4_f4:.2}"
    );
    assert!(
        luma_r0 > luma_bare + 5.0 && diff_r0_f0 < 2.0,
        "reopened frame 0 mismatch: r0={luma_r0:.2}, f0={luma_f0:.2}, diff={diff_r0_f0:.2}"
    );
    assert!(
        luma_r4 > luma_bare + 5.0 && diff_r4_f4 < 2.0,
        "reopened frame 4 mismatch: r4={luma_r4:.2}, f4={luma_f4:.2}, diff={diff_r4_f4:.2}"
    );

    // 7. Missing .bsnow frame must fail loudly instead of silently omitting snow.
    let mut removed = 0usize;
    for entry in std::fs::read_dir(&blendcache_snow).unwrap() {
        let key_dir = entry.unwrap().path();
        let f4_bsnow = key_dir.join(ba_snow_gpu::cache::frame_name(4));
        if f4_bsnow.is_file() {
            std::fs::remove_file(&f4_bsnow).unwrap();
            removed += 1;
        }
    }
    assert_eq!(removed, 1, "expected exactly one snow_000004.bsnow");
    let err = s2
        .call(
            "render.frame",
            json!({
                "frame": 4,
                "engine": "CYCLES",
                "device": "CPU",
                "samples": 4,
                "width": 64,
                "height": 48,
                "attach": "none",
                "path": root.join("missing_f4.png"),
            }),
        )
        .expect_err("render.frame must fail loudly when referenced .bsnow is missing");
    let msg = err.to_string();
    assert!(
        msg.contains("snow_000004.bsnow"),
        "error must name missing .bsnow frame: {msg}"
    );
}