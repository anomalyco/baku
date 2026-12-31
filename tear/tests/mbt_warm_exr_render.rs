//! End-to-end Tear coverage for persistent warm Cycles worker reuse on
//! `s.render_exr()` / `ba_scene_render_exr` and standalone `ba_scene_render_ex`.
//!
//! Covers:
//! 1. `ba run <script.blood> --session <sess> --no-qa` keeps the exact same
//!    `blood.worker_pid` across consecutive invocations and reports
//!    `worker_render_ms > 0.0`.
//! 2. Warm EXR header encoding (single-part ZIP16 lossless scanline, increasing
//!    line order, `colorInteropID = lin_rec709_scene`), exact channel sets,
//!    HDR > 1.0 preservation, valid alpha in `0..=1`, and
//!    `transmittance == 1 - alpha`.
//! 3. Asymmetric-scene pixel parity (top-down row order + RGB/luminance
//!    agreement) against one-shot `ba-cycles-worker --aovs beauty --out-exr`.
//! 4. Consecutive noisy -> denoised -> noisy EXR frames are all non-black (#582).
//! 5. Moving camera, changing emission, and non-zero shutter produce updated,
//!    non-stale frames without respawning the worker.
//! 6. Cold-path fallbacks (`beauty,depth,normal` and `transparent_film: true`)
//!    still emit expected channels and sky alpha == 0.
//! 7. Standalone `ba_scene_render_exr` and `ba_scene_render_ex` (without
//!    `ba-daemon` or `LIVE_FULL_HOOK`) reuse `Document.warm` across frames and
//!    terminate the worker on `ba_scene_free`.

use std::{
    collections::BTreeMap,
    env,
    ffi::{CStr, CString},
    fs,
    path::{Path, PathBuf},
    process::Command,
    time::{Duration, Instant},
};

use exr::prelude::*;
use serde_json::Value;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("tear lives directly under repo root")
        .to_path_buf()
}

fn find_cycles_worker() -> Option<PathBuf> {
    if let Some(raw) = env::var_os("BA_CYCLES_WORKER").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(&raw);
        assert!(
            p.is_file(),
            "BA_CYCLES_WORKER points to missing file: {}",
            p.display()
        );
        return Some(fs::canonicalize(&p).unwrap_or(p));
    }
    let exe = format!("ba-cycles-worker{}", env::consts::EXE_SUFFIX);
    let mut candidates = Vec::new();
    if let Some(home) = env::var_os("HOME").or_else(|| env::var_os("USERPROFILE")) {
        let home = PathBuf::from(home);
        candidates.push(home.join(".local/share/baku/current/lib/cycles").join(&exe));
        candidates.push(home.join(".local/bin").join(&exe));
    }
    candidates.push(
        repo_root()
            .join("build/ba-cycles-worker/package")
            .join(&exe),
    );
    candidates.push(repo_root().join("target/release").join(&exe));
    candidates.push(repo_root().join("target/debug").join(&exe));
    if let Some(td) = env::var_os("CARGO_TARGET_DIR").filter(|v| !v.is_empty()) {
        let td = PathBuf::from(td);
        candidates.push(td.join("release").join(&exe));
        candidates.push(td.join("debug").join(&exe));
    }
    candidates.into_iter().find_map(|cand| {
        cand.is_file()
            .then(|| fs::canonicalize(&cand).unwrap_or(cand))
    })
}

fn find_bin(env_key: &str, name: &str) -> Option<PathBuf> {
    if let Some(raw) = env::var_os(env_key).filter(|v| !v.is_empty()) {
        let p = PathBuf::from(&raw);
        assert!(
            p.is_file(),
            "{env_key} points to missing file: {}",
            p.display()
        );
        return Some(fs::canonicalize(&p).unwrap_or(p));
    }
    let exe = format!("{name}{}", env::consts::EXE_SUFFIX);
    let root = repo_root();
    let mut dirs = Vec::new();
    if let Some(dir) = env::var_os("BA_TEAR_BIN_DIR").filter(|v| !v.is_empty()) {
        dirs.push(PathBuf::from(dir));
    }
    if let Some(td) = env::var_os("CARGO_TARGET_DIR").filter(|v| !v.is_empty()) {
        dirs.push(PathBuf::from(td).join("blood-host/bin"));
    }
    dirs.push(root.join("target/blood-host/bin"));
    dirs.push(root.join("dist/blood-host/bin"));
    for d in dirs {
        let cand = d.join(&exe);
        if cand.is_file() {
            return Some(fs::canonicalize(&cand).unwrap_or(cand));
        }
    }
    None
}

fn has_blood_compiler() -> bool {
    Command::new("blood")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
}

struct ExrData {
    width: usize,
    height: usize,
    channels: BTreeMap<String, Vec<f32>>,
}

impl ExrData {
    fn read(path: &Path) -> Self {
        assert!(path.is_file(), "expected EXR file at {}", path.display());
        let img = read_first_flat_layer_from_file(path)
            .unwrap_or_else(|e| panic!("failed to read EXR {}: {e}", path.display()));
        let size = img.layer_data.size;
        let mut channels = BTreeMap::new();
        for ch in img.layer_data.channel_data.list {
            let vals: Vec<f32> = ch.sample_data.values_as_f32().collect();
            assert_eq!(
                vals.len(),
                size.x() * size.y(),
                "channel {} length mismatch in {}",
                ch.name,
                path.display()
            );
            channels.insert(ch.name.to_string(), vals);
        }
        Self {
            width: size.x(),
            height: size.y(),
            channels,
        }
    }

    fn keys(&self) -> Vec<&str> {
        self.channels.keys().map(String::as_str).collect()
    }

    fn ch(&self, name: &str) -> &[f32] {
        self.channels
            .get(name)
            .unwrap_or_else(|| panic!("missing channel '{name}'; have {:?}", self.keys()))
    }

    fn assert_all_finite(&self, label: &str) {
        for (name, vals) in &self.channels {
            for (i, &v) in vals.iter().enumerate() {
                assert!(v.is_finite(), "{label}: non-finite {name}[{i}] = {v}");
            }
        }
    }

    fn mean_luma(&self, prefix: &str) -> f64 {
        let r = self.ch(&format!("{prefix}R"));
        let g = self.ch(&format!("{prefix}G"));
        let b = self.ch(&format!("{prefix}B"));
        let sum: f64 = (0..r.len())
            .map(|i| 0.2126 * r[i] as f64 + 0.7152 * g[i] as f64 + 0.0722 * b[i] as f64)
            .sum();
        sum / r.len() as f64
    }

    fn max_val(&self, name: &str) -> f32 {
        self.ch(name)
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max)
    }

    fn quad_mean(&self, name: &str, right: bool, bottom: bool) -> f64 {
        let vals = self.ch(name);
        let x0 = if right { self.width / 2 } else { 0 };
        let x1 = if right { self.width } else { self.width / 2 };
        let y0 = if bottom { self.height / 2 } else { 0 };
        let y1 = if bottom { self.height } else { self.height / 2 };
        let mut sum = 0.0f64;
        let mut n = 0usize;
        for y in y0..y1 {
            for x in x0..x1 {
                sum += vals[y * self.width + x] as f64;
                n += 1;
            }
        }
        sum / n as f64
    }

    fn rgb_mae(&self, other: &Self, flip_y: bool) -> f64 {
        assert_eq!((self.width, self.height), (other.width, other.height));
        let mut sum = 0.0f64;
        let n = self.width * self.height;
        for ch in ["beauty.R", "beauty.G", "beauty.B"] {
            let a = self.ch(ch);
            let b = other.ch(ch);
            for y in 0..self.height {
                let by = if flip_y { self.height - 1 - y } else { y };
                for x in 0..self.width {
                    sum += (a[y * self.width + x] as f64 - b[by * self.width + x] as f64).abs();
                }
            }
        }
        sum / (n * 3) as f64
    }
}

fn assert_warm_exr_header(path: &Path) {
    let meta = exr::meta::MetaData::read_from_file(path, false)
        .unwrap_or_else(|e| panic!("read EXR metadata {}: {e}", path.display()));
    assert_eq!(
        meta.headers.len(),
        1,
        "{}: expected single-part EXR",
        path.display()
    );
    let hdr = &meta.headers[0];
    assert_eq!(
        hdr.compression,
        exr::compression::Compression::ZIP16,
        "{}: expected ZIP16 compression",
        path.display()
    );
    assert!(
        matches!(hdr.blocks, exr::meta::BlockDescription::ScanLines),
        "{}: expected scanline blocks, got {:?}",
        path.display(),
        hdr.blocks
    );
    assert_eq!(
        hdr.line_order,
        exr::meta::attribute::LineOrder::Increasing,
        "{}: expected increasing line order",
        path.display()
    );
    assert_eq!(
        hdr.own_attributes
            .other
            .get(&Text::from(ba_imaging::COLOR_INTEROP_ID_ATTR)),
        Some(&AttributeValue::Text(Text::from(
            ba_imaging::LIN_REC709_SCENE
        ))),
        "{}: expected colorInteropID=lin_rec709_scene",
        path.display()
    );
}

struct DaemonGuard {
    ba: PathBuf,
    daemon: PathBuf,
    runtime_dir: PathBuf,
    session: String,
}

impl Drop for DaemonGuard {
    fn drop(&mut self) {
        let _ = Command::new(&self.ba)
            .args([
                "daemon",
                "stop",
                "--session",
                &self.session,
                "--runtime-dir",
            ])
            .arg(&self.runtime_dir)
            .env("BAKU_DAEMON_BIN", &self.daemon)
            .output();
    }
}

#[allow(clippy::too_many_arguments)]
fn run_blood_script(
    ba: &Path,
    daemon: &Path,
    worker: &Path,
    sdk: &Path,
    runtime_dir: &Path,
    workdir: &Path,
    session: &str,
    script: &Path,
) -> Value {
    let out = Command::new(ba)
        .current_dir(workdir)
        .arg("run")
        .arg(script)
        .args(["--session", session, "--no-qa", "--runtime-dir"])
        .arg(runtime_dir)
        .env("BAKU_DAEMON_BIN", daemon)
        .env("BAKU_BLOOD_SDK", sdk)
        .env("BA_CYCLES_WORKER", worker)
        .env("BAKU_GPU", "0")
        .env_remove("BA_NATIVE")
        .output()
        .expect("spawn ba run");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "ba run {} failed ({})\nstdout:\n{stdout}\nstderr:\n{stderr}",
        script.display(),
        out.status
    );
    serde_json::from_str(stdout.trim()).unwrap_or_else(|e| {
        panic!("failed to parse ba run envelope ({e}):\nstdout:\n{stdout}\nstderr:\n{stderr}")
    })
}

#[test]
fn warm_exr_daemon_session_reuses_worker_and_matches_oneshot() {
    let Some(worker) = find_cycles_worker() else {
        eprintln!("skipping warm_exr_daemon_session: ba-cycles-worker not found");
        return;
    };
    let (Some(ba), Some(daemon)) = (
        find_bin("BA_NATIVE_CLI", "ba"),
        find_bin("BAKU_DAEMON_BIN", "ba-daemon"),
    ) else {
        eprintln!("skipping warm_exr_daemon_session: ba or ba-daemon binary not built");
        return;
    };
    if !has_blood_compiler() {
        eprintln!("skipping warm_exr_daemon_session: blood compiler not on PATH");
        return;
    }
    let sdk = repo_root().join("bindings/blood");
    assert!(
        sdk.join("baku.blood").is_file(),
        "missing Blood SDK at {}",
        sdk.display()
    );

    // Keep runtime dir short so Unix domain socket paths stay well under SUN_LEN.
    let rt = tempfile::Builder::new()
        .prefix("bwrt")
        .tempdir_in("/tmp")
        .expect("runtime tempdir");
    let work = tempfile::Builder::new()
        .prefix("bwexr")
        .tempdir()
        .expect("work tempdir");
    let session = format!("warmexr{}", std::process::id());
    let _guard = DaemonGuard {
        ba: ba.clone(),
        daemon: daemon.clone(),
        runtime_dir: rt.path().to_path_buf(),
        session: session.clone(),
    };

    let script1 = work.path().join("run1.blood");
    fs::write(
        &script1,
        r#"use baku

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let f = baku.Film { width: 64u32, height: 48u32, samples: 8u32, device: "CPU" }
    s.sky(0.02, 0.03, 0.05)?
    let _ = s.light(baku.area(120.0, 2.0).at(0.0, -3.0, 2.5).look_at(0.0, 0.0, 0.0))?

    // Strongly asymmetric HDR scene:
    //   upper-left:  bright HDR red box   (x=-1.2, z=+0.9)
    //   lower-right: bright HDR green box (x=+1.2, z=-0.9)
    //   upper-right: open sky (for transparent_film alpha == 0 check)
    let red_mat = s.material("RedEmit", baku.pbr(0.0, 0.0, 0.0, 0.0, 0.5).emit(1.0, 0.05, 0.02, 6.0))?
    let green_mat = s.material("GreenEmit", baku.pbr(0.0, 0.0, 0.0, 0.0, 0.5).emit(0.05, 1.0, 0.1, 4.0))?
    let _ = s.box("UpperLeftRed", 1.1, 0.8, 0.9)?.at(-1.2, 0.0, 0.9)?.mat(red_mat)?
    let _ = s.box("LowerRightGreen", 1.1, 0.8, 0.9)?.at(1.2, 0.0, -0.9)?.mat(green_mat)?

    s.shot(baku.Shot {
        frame: 0u32,
        name: "Asym0",
        camera: baku.camera(35.0).at(0.0, -5.0, 0.0).look_at(0.0, 0.0, 0.0),
    })?
    s.frame(0u32)?
    baku.scene_export_bsg1(s.handle, c"asym.bsg", c"asym.bin", 64u32, 48u32, 8u32)?

    // Warm path: noisy -> denoised -> noisy (#582 invariant)
    s.render_exr(f, 0u32, baku.ExrOptions { passes: "beauty", denoise: false, transparent_film: false }, "f0_noisy.exr")?
    s.render_exr(f, 0u32, baku.ExrOptions { passes: "beauty", denoise: true, transparent_film: false }, "f0_denoised.exr")?
    s.render_exr(f, 0u32, baku.ExrOptions { passes: "beauty", denoise: false, transparent_film: false }, "f0_noisy_again.exr")?

    // Warm path: combined-derived AOVs + diagnostic clay PNG and EXR + non-zero shutter
    s.render_exr(f, 0u32, baku.ExrOptions { passes: "beauty,alpha,transmittance", denoise: false, transparent_film: false }, "f0_bat.exr")?
    s.render_exr(f, 0u32, baku.ExrOptions { passes: "clay", denoise: false, transparent_film: false }, "f0_clay.png")?
    s.render_exr(f, 0u32, baku.ExrOptions { passes: "clay", denoise: false, transparent_film: false }, "f0_clay.exr")?
    let f_shutter = baku.Film { width: 64u32, height: 48u32, samples: 8u32, device: "CPU", shutter: 0.5 }
    s.render_exr(f_shutter, 0u32, baku.ExrOptions { passes: "beauty", denoise: false, transparent_film: false }, "f0_shutter.exr")?

    // Cold-path fallbacks: extra AOVs and transparent_film
    s.render_exr(f, 0u32, baku.ExrOptions { passes: "beauty,depth,normal", denoise: false, transparent_film: false }, "f0_multi_aov.exr")?
    s.render_exr(f, 0u32, baku.ExrOptions { passes: "beauty,alpha,transmittance", denoise: false, transparent_film: true }, "f0_transparent.exr")?

    // Moving camera on frame 1 (no stale cache)
    s.shot(baku.Shot {
        frame: 1u32,
        name: "Moved1",
        camera: baku.camera(35.0).at(2.8, -5.0, 1.8).look_at(0.5, 0.0, 0.0),
    })?
    s.render_exr(f, 1u32, baku.ExrOptions { passes: "beauty", denoise: false, transparent_film: false }, "f1_moved_cam.exr")?

    // Changing emission on frame 1 (no stale cache)
    let _ = red_mat.update(baku.pbr(0.0, 0.0, 0.0, 0.0, 0.5).emit(0.02, 0.15, 1.0, 8.0))?
    s.render_exr(f, 1u32, baku.ExrOptions { passes: "beauty", denoise: false, transparent_film: false }, "f1_blue_emit.exr")?
}
"#,
    )
    .expect("write run1.blood");

    let script2 = work.path().join("run2.blood");
    fs::write(
        &script2,
        r#"use baku

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let f = baku.Film { width: 64u32, height: 48u32, samples: 8u32, device: "CPU" }
    s.shot(baku.Shot {
        frame: 2u32,
        name: "SecondRun",
        camera: baku.camera(35.0).at(-2.0, -5.0, -0.5).look_at(0.0, 0.0, 0.0),
    })?
    s.render_exr(f, 2u32, baku.ExrOptions { passes: "beauty", denoise: false, transparent_film: false }, "run2_f2.exr")?
    s.render_exr(f, 2u32, baku.ExrOptions { passes: "beauty", denoise: true, transparent_film: false }, "run2_f2_den.exr")?
}
"#,
    )
    .expect("write run2.blood");

    let env1 = run_blood_script(
        &ba,
        &daemon,
        &worker,
        &sdk,
        rt.path(),
        work.path(),
        &session,
        &script1,
    );
    let env2 = run_blood_script(
        &ba,
        &daemon,
        &worker,
        &sdk,
        rt.path(),
        work.path(),
        &session,
        &script2,
    );

    // Invariants 1 & 2: persistent worker_pid across consecutive `ba run --session` + worker_render_ms > 0.
    assert_eq!(env1["ok"], true, "run1 envelope: {env1}");
    assert_eq!(
        env1["engine"], "ba-daemon",
        "run1 must execute in ba-daemon: {env1}"
    );
    assert_eq!(env2["ok"], true, "run2 envelope: {env2}");
    assert_eq!(
        env2["engine"], "ba-daemon",
        "run2 must execute in ba-daemon: {env2}"
    );

    let pid1 = env1["blood"]["worker_pid"]
        .as_u64()
        .unwrap_or_else(|| panic!("run1 blood.worker_pid is null/missing: {env1}"));
    let pid2 = env2["blood"]["worker_pid"]
        .as_u64()
        .unwrap_or_else(|| panic!("run2 blood.worker_pid is null/missing: {env2}"));
    assert!(pid1 > 0);
    assert_eq!(
        pid1, pid2,
        "expected identical persistent ba-cycles-worker PID across consecutive ba run --session calls"
    );

    let wms1 = env1["worker_render_ms"]
        .as_f64()
        .unwrap_or_else(|| panic!("run1 missing worker_render_ms: {env1}"));
    let wms2 = env2["worker_render_ms"]
        .as_f64()
        .unwrap_or_else(|| panic!("run2 missing worker_render_ms: {env2}"));
    assert!(wms1 > 0.0, "run1 worker_render_ms must be > 0, got {wms1}");
    assert!(wms2 > 0.0, "run2 worker_render_ms must be > 0, got {wms2}");
    eprintln!(
        "warm_exr_daemon_session: worker_pid={pid1} (reused), run1_ms={wms1}, run2_ms={wms2}"
    );

    // One-shot reference render of the exact exported frame-0 BSG1 snapshot.
    let oneshot_path = work.path().join("oneshot_beauty.exr");
    let os_out = Command::new(&worker)
        .arg("--scene")
        .arg(work.path().join("asym.bsg"))
        .arg("--arena")
        .arg(work.path().join("asym.bin"))
        .args(["--device", "CPU", "--aovs", "beauty", "--out-exr"])
        .arg(&oneshot_path)
        .output()
        .expect("run one-shot ba-cycles-worker");
    assert!(
        os_out.status.success(),
        "one-shot ba-cycles-worker failed: {}",
        String::from_utf8_lossy(&os_out.stderr)
    );

    // Invariant 3: warm EXR headers, exact channels, HDR > 1.0, alpha & transmittance.
    for name in [
        "f0_noisy.exr",
        "f0_denoised.exr",
        "f0_noisy_again.exr",
        "f0_bat.exr",
        "f0_clay.exr",
        "f0_shutter.exr",
        "f1_moved_cam.exr",
        "f1_blue_emit.exr",
        "run2_f2.exr",
        "run2_f2_den.exr",
    ] {
        assert_warm_exr_header(&work.path().join(name));
    }

    let f0_noisy = ExrData::read(&work.path().join("f0_noisy.exr"));
    let f0_den = ExrData::read(&work.path().join("f0_denoised.exr"));
    let f0_noisy2 = ExrData::read(&work.path().join("f0_noisy_again.exr"));
    let f0_bat = ExrData::read(&work.path().join("f0_bat.exr"));
    let f0_clay_exr = ExrData::read(&work.path().join("f0_clay.exr"));
    let f0_shutter = ExrData::read(&work.path().join("f0_shutter.exr"));
    let f1_moved = ExrData::read(&work.path().join("f1_moved_cam.exr"));
    let f1_blue = ExrData::read(&work.path().join("f1_blue_emit.exr"));
    let run2_f2 = ExrData::read(&work.path().join("run2_f2.exr"));
    let run2_f2_den = ExrData::read(&work.path().join("run2_f2_den.exr"));
    let oneshot = ExrData::read(&oneshot_path);

    for (label, exr) in [
        ("f0_noisy", &f0_noisy),
        ("f0_denoised", &f0_den),
        ("f0_noisy_again", &f0_noisy2),
        ("f0_bat", &f0_bat),
        ("f0_clay", &f0_clay_exr),
        ("f0_shutter", &f0_shutter),
        ("f1_moved_cam", &f1_moved),
        ("f1_blue_emit", &f1_blue),
        ("run2_f2", &run2_f2),
        ("run2_f2_den", &run2_f2_den),
    ] {
        assert_eq!((exr.width, exr.height), (64, 48), "{label} dimensions");
        exr.assert_all_finite(label);
    }

    assert_eq!(
        f0_noisy.keys(),
        vec!["beauty.A", "beauty.B", "beauty.G", "beauty.R"]
    );
    assert_eq!(
        f0_bat.keys(),
        vec![
            "alpha",
            "beauty.A",
            "beauty.B",
            "beauty.G",
            "beauty.R",
            "transmittance"
        ]
    );
    assert_eq!(f0_clay_exr.keys(), vec!["A", "B", "G", "R"]);
    assert!(
        f0_clay_exr.mean_luma("") > 0.01,
        "clay EXR must be non-black"
    );

    let clay_png = image::open(work.path().join("f0_clay.png"))
        .expect("open f0_clay.png")
        .into_rgba8();
    assert_eq!(clay_png.dimensions(), (64, 48));
    let clay_max = clay_png
        .pixels()
        .map(|p| p[0].max(p[1]).max(p[2]))
        .max()
        .unwrap_or(0);
    assert!(clay_max > 16, "clay PNG must be non-black, max={clay_max}");

    assert!(
        f0_noisy.max_val("beauty.R") > 2.0,
        "expected HDR red > 2.0, got {}",
        f0_noisy.max_val("beauty.R")
    );
    assert!(
        f0_noisy.max_val("beauty.G") > 2.0,
        "expected HDR green > 2.0, got {}",
        f0_noisy.max_val("beauty.G")
    );

    let ba_a = f0_bat.ch("beauty.A");
    let alpha = f0_bat.ch("alpha");
    let trans = f0_bat.ch("transmittance");
    for i in 0..alpha.len() {
        assert!(
            (0.0..=1.0).contains(&alpha[i]),
            "alpha[{i}]={} out of range",
            alpha[i]
        );
        assert!(
            (ba_a[i] - alpha[i]).abs() < 1e-6,
            "beauty.A[{i}] != alpha[{i}]"
        );
        assert!(
            (trans[i] - (1.0 - alpha[i])).abs() < 1e-6,
            "transmittance[{i}]={} != 1 - alpha[{}]={}",
            trans[i],
            i,
            alpha[i]
        );
    }

    // Invariant 4: asymmetric-scene top-down row order + pixel parity vs one-shot worker.
    let ul_r = f0_noisy.quad_mean("beauty.R", false, false);
    let ll_r = f0_noisy.quad_mean("beauty.R", false, true);
    let lr_g = f0_noisy.quad_mean("beauty.G", true, true);
    let ur_g = f0_noisy.quad_mean("beauty.G", true, false);
    eprintln!("quadrants: ul_r={ul_r:.3} ll_r={ll_r:.3} lr_g={lr_g:.3} ur_g={ur_g:.3}");
    assert!(
        ul_r > ll_r * 5.0 && ul_r > 0.3,
        "upper-left red box must be in top-left (top-down): ul_r={ul_r}, ll_r={ll_r}"
    );
    assert!(
        lr_g > ur_g * 5.0 && lr_g > 0.2,
        "lower-right green box must be in bottom-right (top-down): lr_g={lr_g}, ur_g={ur_g}"
    );

    assert_eq!(
        oneshot.keys(),
        vec!["beauty.A", "beauty.B", "beauty.G", "beauty.R"]
    );
    let mae = f0_noisy.rgb_mae(&oneshot, false);
    let mae_flipped = f0_noisy.rgb_mae(&oneshot, true);
    eprintln!("parity vs one-shot: mae={mae:.6}, mae_flipped={mae_flipped:.6}");
    assert!(
        mae < 0.02,
        "warm EXR diverged from one-shot ba-cycles-worker --aovs beauty: mae={mae}"
    );
    assert!(
        mae_flipped > mae * 10.0 && mae_flipped > 0.1,
        "scene should strongly distinguish upright from vertically flipped: mae={mae}, flipped={mae_flipped}"
    );

    // Invariant 5: consecutive noisy -> denoised -> noisy all non-black (#582).
    for (label, exr) in [
        ("f0_noisy", &f0_noisy),
        ("f0_denoised", &f0_den),
        ("f0_noisy_again", &f0_noisy2),
        ("f0_shutter", &f0_shutter),
        ("run2_f2", &run2_f2),
        ("run2_f2_den", &run2_f2_den),
    ] {
        let luma = exr.mean_luma("beauty.");
        eprintln!("{label}: mean_luma={luma:.4}");
        assert!(
            luma > 0.05,
            "{label} came back black/near-black: mean_luma={luma}"
        );
    }

    // Invariant 6: moving camera and changing emission produce distinct frames.
    let cam_diff = f0_noisy.rgb_mae(&f1_moved, false);
    let emit_diff = f1_moved.rgb_mae(&f1_blue, false);
    let run2_diff = f1_blue.rgb_mae(&run2_f2, false);
    eprintln!(
        "frame diffs: cam_diff={cam_diff:.4}, emit_diff={emit_diff:.4}, run2_diff={run2_diff:.4}"
    );
    assert!(
        cam_diff > 0.05,
        "moving camera produced stale frame: diff={cam_diff}"
    );
    assert!(
        emit_diff > 0.05,
        "changing emission produced stale frame: diff={emit_diff}"
    );
    assert!(
        f1_blue.max_val("beauty.B") > 2.0,
        "expected updated HDR blue emission > 2.0, got {}",
        f1_blue.max_val("beauty.B")
    );
    assert!(
        run2_diff > 0.05,
        "second ba run camera move produced stale frame: diff={run2_diff}"
    );

    // Invariant 7: cold-path fallbacks (multi-AOV + transparent_film).
    let multi = ExrData::read(&work.path().join("f0_multi_aov.exr"));
    multi.assert_all_finite("f0_multi_aov");
    for required in [
        "beauty.R", "beauty.G", "beauty.B", "beauty.A", "depth", "normal.R", "normal.G", "normal.B",
    ] {
        assert!(
            multi.channels.contains_key(required),
            "f0_multi_aov missing {required}; have {:?}",
            multi.keys()
        );
    }

    let transp = ExrData::read(&work.path().join("f0_transparent.exr"));
    transp.assert_all_finite("f0_transparent");
    assert_eq!(
        transp.keys(),
        vec![
            "alpha",
            "beauty.A",
            "beauty.B",
            "beauty.G",
            "beauty.R",
            "transmittance"
        ]
    );
    let t_alpha = transp.ch("alpha");
    let t_trans = transp.ch("transmittance");
    // Top-right corner (x=63, y=0) is open sky.
    let sky_idx = 63;
    assert_eq!(
        t_alpha[sky_idx], 0.0,
        "expected sky alpha == 0 with transparent_film"
    );
    assert_eq!(
        t_trans[sky_idx], 1.0,
        "expected sky transmittance == 1 with transparent_film"
    );
    assert!(
        transp.max_val("alpha") > 0.9,
        "expected opaque box pixels with alpha > 0.9 in transparent_film EXR"
    );
}

#[cfg(unix)]
fn pid_alive(pid: u32) -> bool {
    #[cfg(target_os = "linux")]
    if let Ok(stat) = fs::read_to_string(format!("/proc/{pid}/stat"))
        && let Some(after_comm) = stat.rsplit(')').next()
        && after_comm.trim_start().starts_with('Z')
    {
        return false;
    }
    // SAFETY: kill(pid, 0) sends no signal; it only checks process existence.
    let rc = unsafe { libc::kill(pid as libc::pid_t, 0) };
    if rc == 0 {
        true
    } else {
        std::io::Error::last_os_error().raw_os_error() != Some(libc::ESRCH)
    }
}

fn last_ffi_err() -> String {
    // SAFETY: ba_last_error always returns a valid NUL-terminated thread-local C string.
    unsafe { CStr::from_ptr(ba_ffi::ba_last_error()) }
        .to_string_lossy()
        .into_owned()
}

#[test]
fn standalone_ba_scene_render_exr_reuses_document_warm_and_cleans_up_on_free() {
    use ba_ffi::{
        BaCamera, BaFilm, BaPbr, BaStatus, ba_scene_add_mesh, ba_scene_assign, ba_scene_free,
        ba_scene_new, ba_scene_pbr, ba_scene_render_ex, ba_scene_render_exr, ba_scene_shot,
        scene_warm_worker_pid,
    };

    let Some(worker) = find_cycles_worker() else {
        eprintln!("skipping standalone_ba_scene_render_exr: ba-cycles-worker not found");
        return;
    };
    // Ensure worker::resolve finds the exact worker even without a bundled SDK dir.
    // SAFETY: single-value test setup pointing at the verified worker executable.
    unsafe { env::set_var("BA_CYCLES_WORKER", &worker) };

    let dir = tempfile::tempdir().expect("tempdir");
    let mut scene = 0u64;
    assert_eq!(
        unsafe { ba_scene_new(&mut scene) },
        BaStatus::Ok,
        "{}",
        last_ffi_err()
    );
    assert_eq!(
        scene_warm_worker_pid(scene),
        None,
        "no worker before first render"
    );

    // Emissive quad facing -Y in the upper-left.
    let xyz: [f32; 12] = [
        -1.5, 0.0, 0.2, //
        -0.2, 0.0, 0.2, //
        -0.2, 0.0, 1.4, //
        -1.5, 0.0, 1.4, //
    ];
    let idx: [u32; 6] = [0, 1, 2, 0, 2, 3];
    let mut mesh_id = 0u32;
    assert_eq!(
        unsafe {
            ba_scene_add_mesh(
                scene,
                c"Quad".as_ptr(),
                xyz.as_ptr(),
                4,
                idx.as_ptr(),
                2,
                &mut mesh_id,
            )
        },
        BaStatus::Ok,
        "{}",
        last_ffi_err()
    );

    let pbr = BaPbr {
        base_color: [0.0, 0.0, 0.0],
        metallic: 0.0,
        roughness: 0.5,
        ior: 1.5,
        specular: 0.5,
        coat: 0.0,
        coat_roughness: 0.03,
        transmission: 0.0,
        sss: 0.0,
        aniso: 0.0,
        emission: [1.0, 0.4, 0.1],
        emission_strength: 5.0,
        volume_absorption_color: [1.0, 1.0, 1.0],
        volume_absorption_density: 0.0,
        volume_scatter_color: [1.0, 1.0, 1.0],
        volume_scatter_density: 0.0,
        volume_anisotropy: 0.0,
        thin_wall: 0,
        bump: 0.0,
        noise_scale: 5.0,
    };
    let mut mat_id = 0u32;
    assert_eq!(
        unsafe { ba_scene_pbr(scene, c"Emit".as_ptr(), &pbr, &mut mat_id) },
        BaStatus::Ok,
        "{}",
        last_ffi_err()
    );
    assert_eq!(
        ba_scene_assign(scene, mesh_id, mat_id),
        BaStatus::Ok,
        "{}",
        last_ffi_err()
    );

    let cam0 = BaCamera {
        eye: [0.0, -4.0, 0.0],
        target: [0.0, 0.0, 0.0],
        lens_mm: 35.0,
        focus_m: 0.0,
        fstop: 0.0,
        shutter: 0.0,
        shutter_open: 0.0,
        shutter_close: 0.0,
        continuous: 0,
    };
    let cam1 = BaCamera {
        eye: [2.5, -4.0, 1.5],
        target: [0.0, 0.0, 0.0],
        ..cam0
    };
    assert_eq!(
        unsafe { ba_scene_shot(scene, 0, c"S0".as_ptr(), &cam0) },
        BaStatus::Ok,
        "{}",
        last_ffi_err()
    );
    assert_eq!(
        unsafe { ba_scene_shot(scene, 1, c"S1".as_ptr(), &cam1) },
        BaStatus::Ok,
        "{}",
        last_ffi_err()
    );

    let film = BaFilm {
        width: 48,
        height: 36,
        samples: 4,
        columns: 0,
        shutter: 0.0,
    };
    let p0 = dir.path().join("s0.exr");
    let p1 = dir.path().join("s1.exr");
    let p2 = dir.path().join("s2.exr");
    let sheet = dir.path().join("sheet.png");
    let cp0 = CString::new(p0.to_str().unwrap()).unwrap();
    let cp1 = CString::new(p1.to_str().unwrap()).unwrap();
    let cp2 = CString::new(p2.to_str().unwrap()).unwrap();
    let csheet = CString::new(sheet.to_str().unwrap()).unwrap();

    assert_eq!(
        unsafe {
            ba_scene_render_exr(
                scene,
                &film,
                c"CPU".as_ptr(),
                0,
                c"beauty".as_ptr(),
                0,
                0,
                cp0.as_ptr(),
            )
        },
        BaStatus::Ok,
        "{}",
        last_ffi_err()
    );
    let pid1 = scene_warm_worker_pid(scene).expect("Document.warm must hold a live worker PID");
    #[cfg(unix)]
    assert!(pid_alive(pid1), "warm worker pid {pid1} should be alive");

    assert_eq!(
        unsafe {
            ba_scene_render_exr(
                scene,
                &film,
                c"CPU".as_ptr(),
                1,
                c"beauty,alpha,transmittance".as_ptr(),
                1,
                0,
                cp1.as_ptr(),
            )
        },
        BaStatus::Ok,
        "{}",
        last_ffi_err()
    );
    assert_eq!(
        scene_warm_worker_pid(scene),
        Some(pid1),
        "second render_exr must reuse Document.warm"
    );

    assert_eq!(
        unsafe {
            ba_scene_render_exr(
                scene,
                &film,
                c"CPU".as_ptr(),
                0,
                c"beauty".as_ptr(),
                0,
                0,
                cp2.as_ptr(),
            )
        },
        BaStatus::Ok,
        "{}",
        last_ffi_err()
    );
    assert_eq!(
        scene_warm_worker_pid(scene),
        Some(pid1),
        "third render_exr must reuse Document.warm"
    );

    // Standalone ba_scene_render_ex (multi-frame contact sheet) must also reuse Document.warm.
    let sheet_film = BaFilm { columns: 2, ..film };
    let frames = [0u32, 1u32];
    assert_eq!(
        unsafe {
            ba_scene_render_ex(
                scene,
                &sheet_film,
                c"CPU".as_ptr(),
                frames.as_ptr(),
                frames.len(),
                0,
                csheet.as_ptr(),
            )
        },
        BaStatus::Ok,
        "{}",
        last_ffi_err()
    );
    assert_eq!(
        scene_warm_worker_pid(scene),
        Some(pid1),
        "ba_scene_render_ex must reuse Document.warm"
    );
    assert!(sheet.is_file(), "contact sheet PNG written");

    assert_warm_exr_header(&p0);
    assert_warm_exr_header(&p1);
    assert_warm_exr_header(&p2);
    let e0 = ExrData::read(&p0);
    let e1 = ExrData::read(&p1);
    let e2 = ExrData::read(&p2);
    assert!(
        e0.max_val("beauty.R") > 2.0,
        "standalone HDR preserved: {}",
        e0.max_val("beauty.R")
    );
    assert!(
        e1.mean_luma("beauty.") > 0.05,
        "standalone denoised frame non-black"
    );
    assert!(
        e2.mean_luma("beauty.") > 0.05,
        "standalone post-denoise noisy frame non-black"
    );
    assert!(
        e0.rgb_mae(&e1, false) > 0.05,
        "standalone frame 1 must differ from frame 0"
    );

    assert_eq!(
        unsafe { ba_scene_free(scene) },
        BaStatus::Ok,
        "{}",
        last_ffi_err()
    );
    assert_eq!(
        scene_warm_worker_pid(scene),
        None,
        "freed scene has no warm worker"
    );

    #[cfg(unix)]
    {
        let deadline = Instant::now() + Duration::from_secs(5);
        while pid_alive(pid1) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(25));
        }
        assert!(
            !pid_alive(pid1),
            "warm worker pid {pid1} was still alive after ba_scene_free"
        );
    }
    eprintln!(
        "standalone_ba_scene_render_exr: reused pid={pid1} across 3 EXRs + 2-frame PNG sheet, cleanly exited on ba_scene_free"
    );
}

#[test]
fn warm_exr_reset_and_resolution_change_never_emit_trailing_bsg1() {
    let Some(worker) = find_cycles_worker() else {
        eprintln!("skipping warm_exr_reset_and_resolution_change: ba-cycles-worker not found");
        return;
    };
    let (Some(ba), Some(daemon)) = (
        find_bin("BA_NATIVE_CLI", "ba"),
        find_bin("BAKU_DAEMON_BIN", "ba-daemon"),
    ) else {
        eprintln!(
            "skipping warm_exr_reset_and_resolution_change: ba or ba-daemon binary not built"
        );
        return;
    };
    if !has_blood_compiler() {
        eprintln!("skipping warm_exr_reset_and_resolution_change: blood compiler not on PATH");
        return;
    }
    let sdk = repo_root().join("bindings/blood");
    assert!(
        sdk.join("baku.blood").is_file(),
        "missing Blood SDK at {}",
        sdk.display()
    );

    let rt = tempfile::Builder::new()
        .prefix("bwbsg")
        .tempdir_in("/tmp")
        .expect("runtime tempdir");
    let work = tempfile::Builder::new()
        .prefix("bwbsgw")
        .tempdir()
        .expect("work tempdir");
    fs::create_dir_all(work.path().join("exr")).expect("create exr dir");
    fs::create_dir_all(work.path().join("frames")).expect("create frames dir");
    let session = format!("warmbsg{}", std::process::id());
    let _guard = DaemonGuard {
        ba: ba.clone(),
        daemon: daemon.clone(),
        runtime_dir: rt.path().to_path_buf(),
        session: session.clone(),
    };

    // Mirrors the hdr-exr-animation warm-session sequence:
    // 1. Render frame 1 then frame 0 at 64x48 (stages frame 0 as a non-empty
    //    delta_arena against frame 1), then re-render the exact same frame 0
    //    snapshot at 128x96 (forces live.cpp `reusable == false` -> Store::init)
    //    and again at 96x64 (reuses the 0-byte delta_arena).
    // 2. `session.reset` on the same warm session.
    // 3. Rebuild the identical scene, run `s.render_exr` (noisy + denoised) and
    //    CLI `--render frames/frame_0000.png --size 128x96 --spp 4 --denoise`.
    // 4. Subsequent `reuse=true` `s.render_exr` + `--render` on frame 1 at
    //    128x96 followed by a 64x48 `s.render_exr` of the same frame 1.
    let shot = work.path().join("shot.blood");
    fs::write(
        &shot,
        r#"use baku;

fn build(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.frame_range(0, 2)?
    s.fps(24)?
    s.sky(0.02, 0.04, 0.08)?
    s.shot(baku.Shot {
        frame: 0,
        name: "Perihelion",
        camera: baku.camera(50.0).at(0.0, -5.0, 1.0).look_at(0.0, 0.0, 0.0),
    })?
    let m = s.material("Sun", baku.pbr(0.8, 0.3, 0.1, 0.0, 0.4).emit(1.0, 0.45, 0.1, 4.0))?
    let o = s.box("Body", 1.0, 1.0, 1.0)?.mat(m)?
    let _ = o.key_loc(0, -1.0, 0.0, 0.0)?
    let _ = o.key_loc(1, 1.0, 0.0, 0.0)?
    let _ = o.key_loc(2, 0.0, 0.0, 0.8)?
}

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let probe = baku.arg_bool("probe", false)
    if !baku.arg_bool("reuse", false) {
        build(s)?
    }
    let raw = baku.ExrOptions { passes: "beauty,alpha,transmittance", denoise: false }
    let oidn = baku.ExrOptions { passes: "beauty,alpha,transmittance", denoise: true }
    if probe {
        let small = baku.Film { width: 64, height: 48, samples: 3, device: "CPU", denoise: false }
        let large = baku.Film { width: 128, height: 96, samples: 3, device: "CPU", denoise: false }
        let mid = baku.Film { width: 96, height: 64, samples: 3, device: "CPU", denoise: true }
        s.render_exr(small, 1, raw, "exr/probe_f1_64.exr")?
        // Frame 0 is staged as a non-empty delta_arena relative to frame 1.
        s.render_exr(small, 0, raw, "exr/probe_f0_64.exr")?
        // Same frame 0 snapshot at a new resolution: must NOT replay the stale
        // non-empty delta_arena (previously failed with `trailing BSG1 data`).
        s.render_exr(large, 0, raw, "exr/probe_f0_128.exr")?
        s.render_exr(large, 0, oidn, "exr/probe_f0_128_den.exr")?
        s.render_exr(mid, 0, oidn, "exr/probe_f0_96_den.exr")?
        // Leave the worker on frame 0 @ 64x48 after a frame-1 -> frame-0 delta
        // right before `session.reset`, matching the eval trial's turn 42.
        s.render_exr(small, 1, raw, "exr/probe_f1_again.exr")?
        s.render_exr(small, 0, oidn, "exr/probe_f0_pre_reset.exr")?
        return
    }
    let f = baku.arg_u32("f", 0u32)
    s.frame(f)?
    let noisy = baku.Film { width: 128, height: 96, samples: 4, device: "CPU", shutter: 0.0, denoise: false }
    let clean = baku.Film { width: 128, height: 96, samples: 4, device: "CPU", shutter: 0.0, denoise: true }
    if f == 0u32 {
        s.render_exr(noisy, f, raw, "exr/frame_0000_noisy.exr")?
        s.render_exr(clean, f, oidn, "exr/frame_0000_denoised.exr")?
    } else {
        s.render_exr(noisy, f, raw, "exr/frame_0001_noisy.exr")?
        s.render_exr(clean, f, oidn, "exr/frame_0001_denoised.exr")?
        let thumb = baku.Film { width: 64, height: 48, samples: 3, device: "CPU", denoise: false }
        s.render_exr(thumb, f, raw, "exr/frame_0001_thumb.exr")?
    }
}
"#,
    )
    .expect("write shot.blood");

    let run_ba = |args: &[&str]| -> String {
        let out = Command::new(&ba)
            .current_dir(work.path())
            .args(args)
            .env("BAKU_DAEMON_BIN", &daemon)
            .env("BAKU_BLOOD_SDK", &sdk)
            .env("BA_CYCLES_WORKER", &worker)
            .env("BAKU_GPU", "0")
            .env_remove("BA_NATIVE")
            .output()
            .expect("spawn ba");
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(
            !stdout.contains("trailing BSG1 data") && !stderr.contains("trailing BSG1 data"),
            "unexpected trailing BSG1 data for ba {args:?}\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
        assert!(
            out.status.success(),
            "ba {args:?} failed ({})\nstdout:\n{stdout}\nstderr:\n{stderr}",
            out.status
        );
        stdout
    };

    let rt_str = rt.path().to_str().expect("utf-8 runtime dir");
    let shot_str = shot.to_str().expect("utf-8 shot path");

    // Step 1: warm s.render_exr probe across frames and resolutions.
    let probe_out = run_ba(&[
        "run",
        shot_str,
        "--session",
        &session,
        "--device",
        "CPU",
        "--no-qa",
        "--runtime-dir",
        rt_str,
        "--",
        "probe=true",
    ]);
    let probe_env: Value = serde_json::from_str(probe_out.trim()).expect("parse probe envelope");
    assert_eq!(probe_env["ok"], true, "probe envelope: {probe_env}");
    let pid_probe = probe_env["blood"]["worker_pid"]
        .as_u64()
        .expect("probe worker_pid");
    assert!(pid_probe > 0);

    // Step 2: session.reset on the warm session.
    let _ = run_ba(&[
        "--session",
        &session,
        "--runtime-dir",
        rt_str,
        "session.reset",
        "--width",
        "128",
        "--height",
        "96",
        "--fps",
        "24",
    ]);

    // Step 3: rebuild identical scene, s.render_exr (noisy + denoised) + --render PNG.
    let f0_out = run_ba(&[
        "run",
        shot_str,
        "--session",
        &session,
        "--device",
        "CPU",
        "--at",
        "0",
        "--render",
        "frames/frame_0000.png",
        "--size",
        "128x96",
        "--spp",
        "4",
        "--denoise",
        "--no-qa",
        "--runtime-dir",
        rt_str,
        "--",
        "f=0",
    ]);
    let f0_env: Value = serde_json::from_str(f0_out.trim()).expect("parse f0 envelope");
    assert_eq!(f0_env["ok"], true, "f0 envelope: {f0_env}");
    let pid_f0 = f0_env["blood"]["worker_pid"]
        .as_u64()
        .expect("f0 worker_pid");
    assert!(pid_f0 > 0);

    // Step 4: subsequent warm s.render_exr (including resolution change) + --render PNG.
    let f1_out = run_ba(&[
        "run",
        shot_str,
        "--session",
        &session,
        "--device",
        "CPU",
        "--at",
        "1",
        "--render",
        "frames/frame_0001.png",
        "--size",
        "128x96",
        "--spp",
        "4",
        "--denoise",
        "--no-qa",
        "--runtime-dir",
        rt_str,
        "--",
        "f=1",
        "reuse=true",
    ]);
    let f1_env: Value = serde_json::from_str(f1_out.trim()).expect("parse f1 envelope");
    assert_eq!(f1_env["ok"], true, "f1 envelope: {f1_env}");
    let pid_f1 = f1_env["blood"]["worker_pid"]
        .as_u64()
        .expect("f1 worker_pid");
    assert_eq!(
        pid_f0, pid_f1,
        "warm worker must stay alive across f0 -> f1"
    );

    // Verify all EXRs and PNGs were written cleanly with expected dimensions and finite HDR pixels.
    for (rel, w, h) in [
        ("exr/probe_f1_64.exr", 64, 48),
        ("exr/probe_f0_64.exr", 64, 48),
        ("exr/probe_f0_128.exr", 128, 96),
        ("exr/probe_f0_128_den.exr", 128, 96),
        ("exr/probe_f0_96_den.exr", 96, 64),
        ("exr/probe_f0_pre_reset.exr", 64, 48),
        ("exr/frame_0000_noisy.exr", 128, 96),
        ("exr/frame_0000_denoised.exr", 128, 96),
        ("exr/frame_0001_noisy.exr", 128, 96),
        ("exr/frame_0001_denoised.exr", 128, 96),
        ("exr/frame_0001_thumb.exr", 64, 48),
    ] {
        let path = work.path().join(rel);
        assert_warm_exr_header(&path);
        let data = ExrData::read(&path);
        assert_eq!((data.width, data.height), (w, h), "{rel} dimensions");
        data.assert_all_finite(rel);
        assert!(data.mean_luma("beauty.") > 0.01, "{rel} must be non-black");
    }
    for rel in ["frames/frame_0000.png", "frames/frame_0001.png"] {
        let meta =
            fs::metadata(work.path().join(rel)).unwrap_or_else(|e| panic!("missing {rel}: {e}"));
        assert!(meta.len() > 0, "{rel} must be non-empty");
    }
    eprintln!(
        "warm_exr_reset_and_resolution_change: pid_probe={pid_probe}, pid_f0={pid_f0}, pid_f1={pid_f1} (0 trailing BSG1 errors)"
    );
}

#[allow(clippy::too_many_arguments)]
fn run_blood_with_args(
    ba: &Path,
    daemon: &Path,
    worker: &Path,
    sdk: &Path,
    runtime_dir: &Path,
    workdir: &Path,
    session: &str,
    script: &Path,
    extra: &[&str],
) -> Value {
    let out = Command::new(ba)
        .current_dir(workdir)
        .arg("run")
        .arg(script)
        .args(["--session", session, "--no-qa", "--runtime-dir"])
        .arg(runtime_dir)
        .args(extra)
        .env("BAKU_DAEMON_BIN", daemon)
        .env("BAKU_BLOOD_SDK", sdk)
        .env("BA_CYCLES_WORKER", worker)
        .env("BAKU_GPU", "0")
        .env_remove("BA_NATIVE")
        .output()
        .expect("spawn ba run");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "ba run {} failed ({})\nstdout:\n{stdout}\nstderr:\n{stderr}",
        script.display(),
        out.status
    );
    serde_json::from_str(stdout.trim()).unwrap_or_else(|e| {
        panic!("failed to parse ba run envelope ({e}):\nstdout:\n{stdout}\nstderr:\n{stderr}")
    })
}

fn run_all_black_case(name: &str, lit: bool) {
    let Some(worker) = find_cycles_worker() else {
        eprintln!("skipping {name}: ba-cycles-worker not found");
        return;
    };
    let (Some(ba), Some(daemon)) = (
        find_bin("BA_NATIVE_CLI", "ba"),
        find_bin("BAKU_DAEMON_BIN", "ba-daemon"),
    ) else {
        eprintln!("skipping {name}: ba or ba-daemon binary not built");
        return;
    };
    if !has_blood_compiler() {
        eprintln!("skipping {name}: blood compiler not on PATH");
        return;
    }
    let sdk = repo_root().join("bindings/blood");
    assert!(
        sdk.join("baku.blood").is_file(),
        "missing Blood SDK at {}",
        sdk.display()
    );
    let rt = tempfile::Builder::new()
        .prefix("abrt")
        .tempdir_in("/tmp")
        .expect("runtime tempdir");
    let work = tempfile::Builder::new()
        .prefix("abw")
        .tempdir()
        .expect("work tempdir");
    let session = format!("{name}{}", std::process::id());
    let _guard = DaemonGuard {
        ba: ba.clone(),
        daemon: daemon.clone(),
        runtime_dir: rt.path().to_path_buf(),
        session: session.clone(),
    };
    let script = work.path().join("allblack.blood");
    fs::write(
        &script,
        r#"use baku

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.clear_lights()?
    if baku.arg_bool("lit", false) {
        s.sky(0.02, 0.03, 0.05)?
        let _ = s.light(baku.area(120.0, 2.0).at(0.0, -3.0, 2.5).look_at(0.0, 0.0, 0.0))?
    } else {
        s.sky(0.0, 0.0, 0.0)?
    }
    let m = s.material("Gray", baku.pbr(0.6, 0.6, 0.6, 0.0, 0.5))?
    let _ = s.box("Box", 1.2, 0.8, 1.0)?.at(0.0, 0.0, 0.0)?.mat(m)?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "Dark",
        camera: baku.camera(35.0).at(0.0, -5.0, 0.0).look_at(0.0, 0.0, 0.0),
    })?
    s.frame(0u32)?
}
"#,
    )
    .expect("write allblack.blood");
    let png_name = if lit { "lit.png" } else { "black.png" };
    let mut extra = vec![
        "--device",
        "CPU",
        "--at",
        "0",
        "--render",
        png_name,
        "--size",
        "48x36",
        "--spp",
        "4",
        "--no-denoise",
    ];
    if lit {
        extra.extend(["--", "lit=true"]);
    }
    let env = run_blood_with_args(
        &ba,
        &daemon,
        &worker,
        &sdk,
        rt.path(),
        work.path(),
        &session,
        &script,
        &extra,
    );
    assert_eq!(env["ok"], true, "envelope: {env}");
    assert_eq!(
        env["engine"], "ba-daemon",
        "must execute in ba-daemon: {env}"
    );
    let render = env["artifacts"]["render"].clone();
    assert_eq!(render["width"], 48, "render artifact: {render}");
    assert_eq!(render["height"], 36, "render artifact: {render}");
    let png = image::open(work.path().join(png_name))
        .unwrap_or_else(|e| panic!("open {png_name}: {e}"))
        .into_rgb8();
    assert_eq!(png.dimensions(), (48, 36));
    let max_png = png
        .pixels()
        .map(|p| p.0[0].max(p.0[1]).max(p.0[2]))
        .max()
        .unwrap_or(0);
    if lit {
        let warning = render.get("warning");
        assert!(
            warning.is_none() || warning.is_some_and(Value::is_null),
            "lit render must not emit all_black warning: {render}"
        );
        assert_eq!(
            render["is_blank"], false,
            "lit render reported blank: {render}"
        );
        assert!(max_png > 16, "lit render PNG is black: max={max_png}");
    } else {
        assert!(
            max_png <= 1,
            "zero-light black-world render should be black (dither allowance <= 1/255), max={max_png}"
        );
        let warning = render["warning"].as_str();
        assert!(
            warning.is_some_and(|w| w.starts_with("all_black:")),
            "expected all_black warning for zero-light black world; artifacts.render={render}, png_max={max_png}"
        );
    }
}

#[test]
fn all_black_warning_fires_for_zero_light_black_world() {
    run_all_black_case("abwarnblk", false);
}

#[test]
fn lit_scene_does_not_emit_all_black_warning() {
    run_all_black_case("abwarnlit", true);
}

#[test]
fn glossy_bounces_capture_interreflected_energy_without_clamp() {
    let Some(worker) = find_cycles_worker() else {
        eprintln!("skipping glossy_bounces: ba-cycles-worker not found");
        return;
    };
    let (Some(ba), Some(daemon)) = (
        find_bin("BA_NATIVE_CLI", "ba"),
        find_bin("BAKU_DAEMON_BIN", "ba-daemon"),
    ) else {
        eprintln!("skipping glossy_bounces: ba or ba-daemon binary not built");
        return;
    };
    if !has_blood_compiler() {
        eprintln!("skipping glossy_bounces: blood compiler not on PATH");
        return;
    }
    let sdk = repo_root().join("bindings/blood");
    assert!(
        sdk.join("baku.blood").is_file(),
        "missing Blood SDK at {}",
        sdk.display()
    );
    let rt = tempfile::Builder::new()
        .prefix("glrt")
        .tempdir_in("/tmp")
        .expect("runtime tempdir");
    let work = tempfile::Builder::new()
        .prefix("glww")
        .tempdir()
        .expect("work tempdir");
    let session = format!("glossy{}", std::process::id());
    let _guard = DaemonGuard {
        ba: ba.clone(),
        daemon: daemon.clone(),
        runtime_dir: rt.path().to_path_buf(),
        session: session.clone(),
    };
    let script = work.path().join("glossy.blood");
    fs::write(
        &script,
        r#"use baku

fn build(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.clear_lights()?
    s.sky(0.0, 0.0, 0.0)?
    let mirror = s.material("Mirror", baku.pbr(0.95, 0.95, 0.95, 1.0, 0.0))?
    let _ = s.box("WallL", 0.1, 4.0, 4.0)?.at(-1.6, 0.0, 0.0)?.mat(mirror)?
    let _ = s.box("WallR", 0.1, 4.0, 4.0)?.at(1.6, 0.0, 0.0)?.mat(mirror)?
    let _ = s.box("WallF", 4.0, 0.1, 4.0)?.at(0.0, 1.8, 0.0)?.mat(mirror)?
    let _ = s.box("WallB", 4.0, 0.1, 4.0)?.at(0.0, -1.8, 0.0)?.mat(mirror)?
    let _ = s.box("WallT", 4.0, 4.0, 0.1)?.at(0.0, 0.0, 1.8)?.mat(mirror)?
    let _ = s.box("WallD", 4.0, 4.0, 0.1)?.at(0.0, 0.0, -1.8)?.mat(mirror)?
    let emit = s.material("Emit", baku.pbr(0.0, 0.0, 0.0, 0.0, 0.5).emit(1.0, 0.2, 0.05, 30.0))?
    let _ = s.box("EmitBox", 0.25, 0.25, 0.25)?.at(0.6, -1.2, 0.5)?.mat(emit)?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "S",
        camera: baku.camera(28.0).at(0.0, -0.8, 0.0).look_at(0.0, 1.2, 0.0),
    })?
    s.frame(0u32)?
}

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    build(s)?
    s.render_settings(baku.RenderSettings { max_bounces: 32, glossy_bounces: 0 })?
    baku.scene_export_bsg1(s.handle, c"g0.bsg", c"g0.bin", 64u32, 48u32, 16u32)?
    s.render_settings(baku.RenderSettings { glossy_bounces: 4 })?
    baku.scene_export_bsg1(s.handle, c"g4.bsg", c"g4.bin", 64u32, 48u32, 16u32)?
    s.render_settings(baku.RenderSettings { glossy_bounces: 16 })?
    baku.scene_export_bsg1(s.handle, c"g16.bsg", c"g16.bin", 64u32, 48u32, 16u32)?
    s.render_settings(baku.RenderSettings { glossy_bounces: 32 })?
    baku.scene_export_bsg1(s.handle, c"g32.bsg", c"g32.bin", 64u32, 48u32, 16u32)?
}
"#,
    )
    .expect("write glossy.blood");
    let env = run_blood_script(
        &ba,
        &daemon,
        &worker,
        &sdk,
        rt.path(),
        work.path(),
        &session,
        &script,
    );
    assert_eq!(env["ok"], true, "glossy export envelope: {env}");

    let mut lumas = Vec::new();
    let mut maxes = Vec::new();
    for bounces in [0u32, 4, 16, 32] {
        let out_exr = work.path().join(format!("g{bounces}.exr"));
        let out = Command::new(&worker)
            .current_dir(work.path())
            .arg("--scene")
            .arg(work.path().join(format!("g{bounces}.bsg")))
            .arg("--arena")
            .arg(work.path().join(format!("g{bounces}.bin")))
            .args(["--device", "CPU", "--aovs", "beauty", "--out-exr"])
            .arg(&out_exr)
            .output()
            .expect("spawn ba-cycles-worker glossy");
        assert!(
            out.status.success(),
            "worker glossy_bounces={bounces} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let data = ExrData::read(&out_exr);
        assert_eq!((data.width, data.height), (64, 48));
        assert_eq!(
            data.keys(),
            vec!["beauty.A", "beauty.B", "beauty.G", "beauty.R"]
        );
        data.assert_all_finite(&format!("glossy{bounces}"));
        let luma = data.mean_luma("beauty.");
        let max = data.max_val("beauty.R");
        eprintln!("glossy_bounces={bounces}: mean_luma={luma:.6} max_R={max:.6}");
        lumas.push(luma);
        maxes.push(max);
    }
    let [l0, l4, l16, l32] = [lumas[0], lumas[1], lumas[2], lumas[3]];
    assert!(
        l4 > 0.001,
        "mirror enclosure glossy=4 produced near-black energy: {l4}"
    );
    assert!(
        l0 < l4 * 0.5,
        "glossy=0 should only retain direct emitter highlight: l0={l0}, l4={l4}"
    );
    assert!(
        l16 > l4 * 1.5 && l16 > l0 * 5.0,
        "glossy=16 must capture extra inter-reflected energy beyond 4/0: l0={l0}, l4={l4}, l16={l16}"
    );
    assert!(
        l32 > l16 * 1.05 && l32 > l4 * 2.0,
        "glossy=32 must not be clamped at a lower cap: l4={l4}, l16={l16}, l32={l32}"
    );
    assert!(
        maxes.iter().all(|m| m.is_finite()),
        "non-finite glossy max: {maxes:?}"
    );
}

#[test]
fn engine_cold_multilayer_exr_matches_assigned_material() {
    let Some(worker) = find_cycles_worker() else {
        eprintln!("skipping engine_multilayer: ba-cycles-worker not found");
        return;
    };
    let (Some(ba), Some(daemon)) = (
        find_bin("BA_NATIVE_CLI", "ba"),
        find_bin("BAKU_DAEMON_BIN", "ba-daemon"),
    ) else {
        eprintln!("skipping engine_multilayer: ba or ba-daemon binary not built");
        return;
    };
    if !has_blood_compiler() {
        eprintln!("skipping engine_multilayer: blood compiler not on PATH");
        return;
    }
    let sdk = repo_root().join("bindings/blood");
    assert!(
        sdk.join("baku.blood").is_file(),
        "missing Blood SDK at {}",
        sdk.display()
    );
    let rt = tempfile::Builder::new()
        .prefix("emlrt")
        .tempdir_in("/tmp")
        .expect("runtime tempdir");
    let work = tempfile::Builder::new()
        .prefix("emlw")
        .tempdir()
        .expect("work tempdir");
    let session = format!("engmulti{}", std::process::id());
    let _guard = DaemonGuard {
        ba: ba.clone(),
        daemon: daemon.clone(),
        runtime_dir: rt.path().to_path_buf(),
        session: session.clone(),
    };
    let script = work.path().join("multi.blood");
    fs::write(
        &script,
        r#"use baku

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.clear_lights()?
    s.sky(0.02, 0.03, 0.05)?
    let _ = s.light(baku.area(120.0, 2.0).at(0.0, -3.0, 2.5).look_at(0.0, 0.0, 0.0))?
    let m = s.material("AlbedoMat", baku.Pbr { base_color: [0.2, 0.5, 0.8], ior: 1.0, roughness: 0.5 })?
    let _ = s.sphere("Ball", 1.0, 64)?.at(0.0, 0.0, 0.0)?.mat(m)?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "S",
        camera: baku.camera(35.0).at(0.0, -5.0, 0.0).look_at(0.0, 0.0, 0.0),
    })?
    s.frame(0u32)?
    let f = baku.Film { width: 64u32, height: 48u32, samples: 8u32, device: "CPU" }
    s.render_exr(f, 0u32, baku.ExrOptions { passes: "beauty,depth,normal,albedo", denoise: false, transparent_film: false }, "multi_engine.exr")?
}
"#,
    )
    .expect("write multi.blood");
    let env = run_blood_script(
        &ba,
        &daemon,
        &worker,
        &sdk,
        rt.path(),
        work.path(),
        &session,
        &script,
    );
    assert_eq!(env["ok"], true, "multi-layer envelope: {env}");
    let exr = ExrData::read(&work.path().join("multi_engine.exr"));
    assert_eq!((exr.width, exr.height), (64, 48));
    assert_eq!(
        exr.keys(),
        vec![
            "albedo.B", "albedo.G", "albedo.R", "beauty.A", "beauty.B", "beauty.G", "beauty.R",
            "depth", "normal.B", "normal.G", "normal.R",
        ]
    );
    exr.assert_all_finite("engine_multilayer");
    let (w, h) = (exr.width, exr.height);
    let (cx, cy) = (w / 2, h / 2);
    let center = cy * w + cx;
    let depth = exr.ch("depth");
    let center_depth = depth[center];
    assert!(
        (3.5..4.5).contains(&center_depth),
        "sphere front center depth should be ~4, got {center_depth}"
    );
    let mut hit_count = 0usize;
    let mut far_depth = 0.0f32;
    for (i, &d) in depth.iter().enumerate() {
        assert!(d >= 0.0 && d.is_finite(), "depth[{i}]={d}");
        if d < 1000.0 {
            hit_count += 1;
            assert!(d > 3.0 && d < 6.5, "hit depth[{i}]={d}");
            far_depth = far_depth.max(d);
        } else {
            assert_eq!(d, 65504.0, "background depth[{i}]={d}");
        }
    }
    assert!(hit_count > w * h / 8, "too few sphere hits: {hit_count}");
    assert!(
        far_depth > center_depth + 0.3,
        "depth must increase from center {center_depth} to silhouette {far_depth}"
    );
    let (nr, ng, nb) = (exr.ch("normal.R"), exr.ch("normal.G"), exr.ch("normal.B"));
    let (ar, ag, ab) = (exr.ch("albedo.R"), exr.ch("albedo.G"), exr.ch("albedo.B"));
    let assigned = [0.2, 0.5, 0.8];
    for i in 0..w * h {
        for (name, values) in [
            ("albedo.R", ar),
            ("albedo.G", ag),
            ("albedo.B", ab),
            ("normal.R", nr),
            ("normal.G", ng),
            ("normal.B", nb),
        ] {
            assert!(
                values[i].is_finite(),
                "{name}[{i}]={} non-finite",
                values[i]
            );
        }
        assert!(
            (0.0..=1.0).contains(&ar[i])
                && (0.0..=1.0).contains(&ag[i])
                && (0.0..=1.0).contains(&ab[i]),
            "albedo out of [0,1] at {i}: [{}, {}, {}]",
            ar[i],
            ag[i],
            ab[i]
        );
    }
    for y in (cy - 6)..=(cy + 6) {
        for x in (cx - 6)..=(cx + 6) {
            let i = y * w + x;
            assert!(depth[i] < 1000.0, "central pixel ({x},{y}) missed sphere");
            let len = (nr[i] * nr[i] + ng[i] * ng[i] + nb[i] * nb[i]).sqrt();
            assert!((len - 1.0).abs() < 0.02, "normal length {len} at ({x},{y})");
            assert!(
                (ar[i] - assigned[0]).abs() < 0.03
                    && (ag[i] - assigned[1]).abs() < 0.03
                    && (ab[i] - assigned[2]).abs() < 0.03,
                "albedo at ({x},{y}) = [{}, {}, {}], expected {assigned:?}",
                ar[i],
                ag[i],
                ab[i]
            );
        }
    }
    assert!(
        exr.mean_luma("beauty.") > 0.01,
        "multilayer beauty is black"
    );
}
#[test]
fn cycles_optix_denoiser_on_cpu_reports_oidn_fallback() {
    let Some(worker) = find_cycles_worker() else {
        eprintln!("skipping cycles_optix_denoiser_on_cpu: ba-cycles-worker not found");
        return;
    };
    // SAFETY: worker::resolve reads this process-wide override on the same test thread.
    unsafe { env::set_var("BA_CYCLES_WORKER", &worker) };
    let dir = tempfile::tempdir().expect("tempdir");
    let mut engine = ba_commands::NativeEngine::new().expect("NativeEngine::new");
    let handlers = ba_commands::HandlerRegistry::new();
    let specs = ba_commands::spec_abi::SpecRegistry::load_all();
    let mut state = ba_commands::SessionState::new("oidn-fallback");
    let mut config = ba_core::engine_abi::BaConfig {
        gpu: ba_core::engine_abi::GpuMode::Off,
        cycles_device: "CPU".into(),
        ..Default::default()
    };
    let dispatch = |cmd: &str,
                    params: Value,
                    engine: &mut ba_commands::NativeEngine,
                    state: &mut ba_commands::SessionState,
                    config: &mut ba_core::engine_abi::BaConfig| {
        handlers
            .dispatch(cmd, &params, engine, state, config, &specs)
            .unwrap_or_else(|e| panic!("{cmd}: {e:?}"))
    };
    dispatch(
        "session.reset",
        serde_json::json!({"width": 32, "height": 32, "samples": 1}),
        &mut engine,
        &mut state,
        &mut config,
    );
    let scene = engine.active_scene().expect("active scene");
    engine.set_str(scene, "render.engine", "CYCLES").unwrap();
    engine.set_str(scene, "cycles.device", "CPU").unwrap();
    engine
        .set_json(scene, "cycles.samples", serde_json::json!(1))
        .unwrap();
    engine
        .set_bool(scene, "cycles.use_denoising", true)
        .unwrap();
    engine.set_str(scene, "cycles.denoiser", "OPTIX").unwrap();
    let camera = ba_ffi::BaCamera {
        eye: [0.0, -5.0, 0.0],
        target: [0.0, 0.0, 0.0],
        lens_mm: 35.0,
        focus_m: 0.0,
        fstop: 0.0,
        shutter: 0.0,
        shutter_open: 0.0,
        shutter_close: 0.0,
        continuous: 0,
    };
    let ((), changed) = ba_ffi::with_engine_scene(&mut engine, |s| unsafe {
        let mut id = 0u32;
        assert_eq!(
            ba_ffi::ba_camera_add(s, c"Cam".as_ptr(), &camera, &mut id),
            ba_ffi::BaStatus::Ok,
            "ba_camera_add"
        );
        assert_eq!(
            ba_ffi::ba_camera_set_active(s, id),
            ba_ffi::BaStatus::Ok,
            "ba_camera_set_active"
        );
    });
    assert!(changed, "camera authoring must mark engine edited");

    let png = dir.path().join("optix_on_cpu.png");
    let reply = dispatch(
        "render.frame",
        serde_json::json!({"frame": 0, "device": "CPU", "path": png}),
        &mut engine,
        &mut state,
        &mut config,
    );
    let warnings = reply["warnings"].as_array().cloned().unwrap_or_default();
    assert!(
        warnings.iter().any(|w| {
            w.as_str()
                .is_some_and(|s| s.contains("OPENIMAGEDENOISE") && s.contains("OPTIX"))
        }),
        "expected OPTIX->OPENIMAGEDENOISE fallback warning, got {warnings:?} reply={reply}"
    );
    assert_eq!(
        warnings
            .iter()
            .filter(|w| w
                .as_str()
                .is_some_and(|s| s.contains("requires the OPTIX backend")))
            .count(),
        1,
        "fallback warning should appear once: {warnings:?}"
    );
    let scene = engine.active_scene().expect("active scene");
    assert_eq!(
        engine.get_json(scene, "cycles.device").unwrap(),
        serde_json::json!("CPU"),
        "cycles.device must be restored after fallback render"
    );
    assert_eq!(
        engine.get_json(scene, "cycles.denoiser").unwrap(),
        serde_json::json!("OPTIX"),
        "cycles.denoiser must be restored after fallback render"
    );
    assert!(png.is_file(), "render output missing");
    assert_eq!(image::image_dimensions(&png).unwrap(), (32, 32));

    engine
        .set_str(scene, "cycles.denoiser", "OPENIMAGEDENOISE")
        .unwrap();
    let png2 = dir.path().join("oidn.png");
    let reply2 = dispatch(
        "render.frame",
        serde_json::json!({"frame": 0, "device": "CPU", "path": png2}),
        &mut engine,
        &mut state,
        &mut config,
    );
    let warnings2 = reply2["warnings"].as_array().cloned().unwrap_or_default();
    assert!(
        !warnings2.iter().any(|w| w
            .as_str()
            .is_some_and(|s| s.contains("requires the OPTIX backend"))),
        "OIDN on CPU must not report an OPTIX fallback: {warnings2:?}"
    );
    assert_eq!(image::image_dimensions(&png2).unwrap(), (32, 32));
}
