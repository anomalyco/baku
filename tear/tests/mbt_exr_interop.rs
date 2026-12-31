//! End-to-end Tear test for OpenEXR `beauty.{R,G,B,A}` interoperability:
//! `ba run` (`s.render_exr`) -> `ba image stats` (default + `--layer`) ->
//! `ba image diff` -> `ba edit conform` (MP4) + `ba edit sheet` + `ba edit verify`.

use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

use exr::prelude::{AttributeValue, Text};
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
    let home = env::var_os("HOME").or_else(|| env::var_os("USERPROFILE"))?;
    let exe = format!("ba-cycles-worker{}", env::consts::EXE_SUFFIX);
    let cand = PathBuf::from(home)
        .join(".local/share/baku/current/lib/cycles")
        .join(exe);
    cand.is_file()
        .then(|| fs::canonicalize(&cand).unwrap_or(cand))
}

fn find_edit_lib_dir() -> Option<PathBuf> {
    if let Some(raw) = env::var_os("BAKU_EDIT_LIB_DIR").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(&raw);
        assert!(
            p.is_dir(),
            "BAKU_EDIT_LIB_DIR points to missing dir: {}",
            p.display()
        );
        return Some(fs::canonicalize(&p).unwrap_or(p));
    }
    let home = env::var_os("HOME").or_else(|| env::var_os("USERPROFILE"))?;
    let cand = PathBuf::from(home).join(".local/share/baku/current/lib/edit");
    cand.is_dir()
        .then(|| fs::canonicalize(&cand).unwrap_or(cand))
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

struct DaemonGuard {
    ba: PathBuf,
    daemon: PathBuf,
    runtime_dir: PathBuf,
    session: String,
}

impl Drop for DaemonGuard {
    fn drop(&mut self) {
        let _ = Command::new(&self.ba)
            .args(["daemon", "stop", "--session", &self.session, "--runtime-dir"])
            .arg(&self.runtime_dir)
            .env("BAKU_DAEMON_BIN", &self.daemon)
            .output();
    }
}

fn run_ok(cmd: &mut Command, label: &str) -> String {
    let out = cmd.output().unwrap_or_else(|e| panic!("spawn {label}: {e}"));
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "{label} failed ({})\nstdout:\n{stdout}\nstderr:\n{stderr}",
        out.status
    );
    stdout
}

#[test]
fn render_exr_beauty_feeds_image_stats_diff_and_edit_conform() {
    let Some(worker) = find_cycles_worker() else {
        eprintln!("skipping mbt_exr_interop: ba-cycles-worker not found");
        return;
    };
    let Some(edit_lib) = find_edit_lib_dir() else {
        eprintln!("skipping mbt_exr_interop: BAKU_EDIT_LIB_DIR / lib/edit not found");
        return;
    };
    let (Some(ba), Some(daemon)) = (
        find_bin("BA_NATIVE_CLI", "ba"),
        find_bin("BAKU_DAEMON_BIN", "ba-daemon"),
    ) else {
        eprintln!("skipping mbt_exr_interop: ba or ba-daemon binary not built");
        return;
    };
    if !has_blood_compiler() {
        eprintln!("skipping mbt_exr_interop: blood compiler not on PATH");
        return;
    }
    let sdk = repo_root().join("bindings/blood");
    assert!(sdk.join("baku.blood").is_file(), "missing Blood SDK");

    let rt = tempfile::Builder::new()
        .prefix("beirt")
        .tempdir_in("/tmp")
        .expect("runtime tempdir");
    let work = tempfile::Builder::new()
        .prefix("beiexr")
        .tempdir()
        .expect("work tempdir");
    let exr_dir = work.path().join("exr");
    fs::create_dir_all(&exr_dir).expect("create exr dir");

    let session = format!("exrinterop{}", std::process::id());
    let _guard = DaemonGuard {
        ba: ba.clone(),
        daemon: daemon.clone(),
        runtime_dir: rt.path().to_path_buf(),
        session: session.clone(),
    };

    let script = work.path().join("render.blood");
    fs::write(
        &script,
        r#"use baku

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let f = baku.Film { width: 64u32, height: 48u32, samples: 8u32, device: "CPU" }
    s.sky(0.02, 0.03, 0.05)?
    let _ = s.light(baku.area(120.0, 2.0).at(0.0, -3.0, 2.5).look_at(0.0, 0.0, 0.0))?

    let red = s.material("RedEmit", baku.pbr(0.0, 0.0, 0.0, 0.0, 0.5).emit(1.0, 0.08, 0.02, 5.0))?
    let green = s.material("GreenEmit", baku.pbr(0.0, 0.0, 0.0, 0.0, 0.5).emit(0.05, 1.0, 0.1, 4.0))?
    let _ = s.box("LeftBox", 1.2, 0.8, 1.0)?.at(-1.1, 0.0, 0.6)?.mat(red)?
    let _ = s.box("RightBox", 1.2, 0.8, 1.0)?.at(1.1, 0.0, -0.6)?.mat(green)?

    s.shot(baku.Shot {
        frame: 0u32,
        name: "F0",
        camera: baku.camera(35.0).at(0.0, -5.0, 0.0).look_at(0.0, 0.0, 0.0),
    })?
    s.render_exr(f, 0u32, baku.ExrOptions { passes: "beauty", denoise: false, transparent_film: false }, "exr/frame_0001.exr")?
    s.render_exr(f, 0u32, baku.ExrOptions { passes: "beauty,depth,normal", denoise: false, transparent_film: false }, "multi.exr")?

    s.shot(baku.Shot {
        frame: 1u32,
        name: "F1",
        camera: baku.camera(35.0).at(2.6, -5.0, 1.6).look_at(0.5, 0.0, 0.0),
    })?
    let _ = red.update(baku.pbr(0.0, 0.0, 0.0, 0.0, 0.5).emit(0.02, 0.2, 1.0, 6.0))?
    s.render_exr(f, 1u32, baku.ExrOptions { passes: "beauty", denoise: false, transparent_film: false }, "exr/frame_0002.exr")?
}
"#,
    )
    .expect("write render.blood");

    // 1. Render 2 beauty EXR frames + 1 multi-AOV EXR via real `ba run`.
    run_ok(
        Command::new(&ba)
            .current_dir(work.path())
            .arg("run")
            .arg(&script)
            .args(["--session", &session, "--no-qa", "--runtime-dir"])
            .arg(rt.path())
            .env("BAKU_DAEMON_BIN", &daemon)
            .env("BAKU_BLOOD_SDK", &sdk)
            .env("BA_CYCLES_WORKER", &worker)
            .env("BAKU_GPU", "0")
            .env_remove("BA_NATIVE"),
        "ba run render.blood",
    );

    let f1 = exr_dir.join("frame_0001.exr");
    let f2 = exr_dir.join("frame_0002.exr");
    for p in [&f1, &f2] {
        let meta = exr::meta::MetaData::read_from_file(p, false).expect("read EXR meta");
        let names: Vec<String> = meta.headers[0]
            .channels
            .list
            .iter()
            .map(|c| c.name.to_string())
            .collect();
        assert_eq!(names, vec!["beauty.A", "beauty.B", "beauty.G", "beauty.R"]);
        assert_eq!(
            meta.headers[0]
                .own_attributes
                .other
                .get(&Text::from(ba_imaging::COLOR_INTEROP_ID_ATTR)),
            Some(&AttributeValue::Text(Text::from(
                ba_imaging::LIN_REC709_SCENE
            )))
        );
    }

    // 2. `ba image stats` directly on the rendered beauty EXRs.
    let stats_out = run_ok(
        Command::new(&ba)
            .current_dir(work.path())
            .args(["image", "stats", "exr/frame_0001.exr", "exr/frame_0002.exr"]),
        "ba image stats",
    );
    let stats_rows: Vec<Value> = stats_out
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("parse stats JSON line"))
        .collect();
    assert_eq!(stats_rows.len(), 2, "stats_out={stats_out}");
    for row in &stats_rows {
        assert_eq!((row["width"].as_u64(), row["height"].as_u64()), (Some(64), Some(48)));
        let mean = row["luma"]["mean"].as_f64().expect("luma.mean");
        let min = row["luma"]["min"].as_u64().expect("luma.min");
        let max = row["luma"]["max"].as_u64().expect("luma.max");
        assert!(mean > 5.0 && max > 100 && max > min, "blank stats: {row}");
    }

    // 3. `ba image stats --layer` on multi-AOV EXR (valid `normal` + invalid `bogus`).
    let norm_out = run_ok(
        Command::new(&ba)
            .current_dir(work.path())
            .args(["image", "stats", "multi.exr", "--layer", "normal"]),
        "ba image stats --layer normal",
    );
    let norm_row: Value = serde_json::from_str(norm_out.trim()).expect("parse normal stats");
    assert_eq!((norm_row["width"].as_u64(), norm_row["height"].as_u64()), (Some(64), Some(48)));

    let bogus = Command::new(&ba)
        .current_dir(work.path())
        .args(["image", "stats", "multi.exr", "--layer", "bogus"])
        .output()
        .expect("spawn bogus layer stats");
    assert!(!bogus.status.success(), "expected --layer bogus to fail");
    let bogus_msg = format!(
        "{}{}",
        String::from_utf8_lossy(&bogus.stdout),
        String::from_utf8_lossy(&bogus.stderr)
    );
    for expected in ["beauty", "normal", "depth"] {
        assert!(
            bogus_msg.contains(expected),
            "expected error to list '{expected}', got: {bogus_msg}"
        );
    }

    // 4. `ba image diff` (pair and --sequence) directly on the rendered beauty EXRs.
    let diff_out = run_ok(
        Command::new(&ba)
            .current_dir(work.path())
            .args(["image", "diff", "exr/frame_0001.exr", "exr/frame_0002.exr"]),
        "ba image diff pair",
    );
    let diff_row: Value = serde_json::from_str(diff_out.trim()).expect("parse diff JSON");
    assert_eq!(diff_row["identical"], false, "diff={diff_row}");
    assert!(diff_row["changed_pixels"].as_u64().unwrap_or(0) > 0, "diff={diff_row}");
    assert!(diff_row["mae"].as_f64().unwrap_or(0.0) > 1.0, "diff={diff_row}");

    let seq_out = run_ok(
        Command::new(&ba)
            .current_dir(work.path())
            .args(["image", "diff", "--sequence", "exr/*.exr"]),
        "ba image diff --sequence",
    );
    let seq_row: Value = serde_json::from_str(seq_out.trim()).expect("parse seq diff JSON");
    assert_eq!(seq_row["identical"], false, "seq_diff={seq_row}");

    // 5. `ba edit sheet` directly on the rendered beauty EXRs.
    let raw_sheet = work.path().join("raw_sheet.png");
    run_ok(
        Command::new(&ba)
            .current_dir(work.path())
            .args([
                "edit",
                "sheet",
                "--project",
                ".",
                "--images",
                "exr/*.exr",
                "--cols",
                "2",
                "--rows",
                "1",
                "--labels",
                "--out",
                "raw_sheet.png",
            ])
            .env("BAKU_EDIT_LIB_DIR", &edit_lib),
        "ba edit sheet --images exr/*.exr",
    );
    let sheet_stats = ba_imaging::compute_image_stats(&raw_sheet).expect("sheet stats");
    assert!(!sheet_stats.is_blank, "contact sheet was blank: {sheet_stats:?}");

    // 6. `ba edit conform` directly on `exr/*.exr` -> MP4, plus `ba edit verify`.
    let mp4 = work.path().join("shot.mp4");
    run_ok(
        Command::new(&ba)
            .current_dir(work.path())
            .args([
                "edit",
                "conform",
                "--project",
                ".",
                "--images",
                "exr/*.exr",
                "--fps",
                "24",
                "--size",
                "64x48",
                "--gpu",
                "false",
                "--out",
                "shot.mp4",
            ])
            .env("BAKU_EDIT_LIB_DIR", &edit_lib),
        "ba edit conform",
    );
    assert!(mp4.is_file() && fs::metadata(&mp4).unwrap().len() > 0, "missing shot.mp4");

    run_ok(
        Command::new(&ba)
            .current_dir(work.path())
            .args(["edit", "verify", "--project", "."])
            .env("BAKU_EDIT_LIB_DIR", &edit_lib),
        "ba edit verify",
    );

    let timing = ba_edit::mp4::inspect(&mp4).expect("inspect shot.mp4");
    assert_eq!(timing.frames, 2);
    assert_eq!(timing.size, [64, 48]);
    assert_eq!(timing.codec, "avc1");

    // 7. Decode the encoded MP4 frames when BAKU_EDIT_LIB_DIR is configured in-process
    //    and assert both frames are non-blank and differ from each other.
    if env::var_os("BAKU_EDIT_LIB_DIR").is_some() {
        let spec = ba_edit::codec::Video {
            rate: ba_edit::time::Rate::new(timing.video_timescale, timing.frame_delta)
                .expect("valid rate"),
            size: timing.size,
            hdr: false,
            crf: 18,
        };
        let mut y_planes: Vec<Vec<u8>> = Vec::new();
        ba_edit::codec::decode(
            &mp4,
            spec,
            timing.frames,
            timing.audio_samples as usize,
            |_idx, planes| {
                y_planes.push(planes[0].to_vec());
                Ok(())
            },
        )
        .expect("decode shot.mp4");
        assert_eq!(y_planes.len(), 2);
        for (i, y) in y_planes.iter().enumerate() {
            let min_y = *y.iter().min().unwrap();
            let max_y = *y.iter().max().unwrap();
            assert!(
                max_y > 60 && max_y - min_y > 30,
                "MP4 frame {i} looks blank: min_y={min_y}, max_y={max_y}"
            );
        }
        assert_ne!(y_planes[0], y_planes[1], "MP4 frames 0 and 1 should differ");
    }
}