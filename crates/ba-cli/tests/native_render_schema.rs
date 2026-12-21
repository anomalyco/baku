//! End-to-end CLI regression test verifying native `render.frame` and
//! `render.sequence` JSON response schemas match legacy `ba-daemon` and
//! `ba_spec` / `ba_mcp` output schemas without falling back to `ba-daemon`.

use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

const FAKE_WORKER_SRC: &str = r#"
use std::fs::File;
use std::io::{BufRead, BufReader, Write};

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
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    let mut seq = 0u64;
    let mut last_files: Vec<std::path::PathBuf> = Vec::new();
    for line in BufReader::new(stdin.lock()).lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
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
            let elapsed_ms = f64::from(spp) * 1.25;
            let shm = std::env::temp_dir()
                .join(format!("ba-fake-cli-{}-{seq}.bin", std::process::id()));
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
            for i in 0..pixels {
                let x = (i as u32) % w;
                let y = (i as u32) / w;
                let px = [
                    ((x * 31 + y * 17 + (seq as u32) * 7 + 20) % 235) as u8,
                    ((x * 13 + y * 23 + 15) % 235) as u8,
                    48,
                    255,
                ];
                buf.extend_from_slice(&px);
            }
            for i in 0..pixels {
                let r = (i % 19) as f32 / 19.0;
                for f in [r, 0.2f32, 0.4f32, 1.0f32] {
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

fn build_fake_worker(dir: &Path) -> PathBuf {
    let src = dir.join("fake_worker.rs");
    let bin = dir.join(format!("ba-cycles-worker{}", std::env::consts::EXE_SUFFIX));
    fs::write(&src, FAKE_WORKER_SRC).unwrap();
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let out = Command::new(rustc)
        .arg(&src)
        .arg("-O")
        .arg("-o")
        .arg(&bin)
        .output()
        .expect("invoke rustc for fake worker");
    assert!(
        out.status.success(),
        "rustc failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    bin
}

fn ba(runtime_dir: &Path, worker: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_ba"));
    cmd.env_remove("BA_NATIVE")
        .env_remove("BA_DAEMON")
        .env_remove("BA_LEGACY_BLENDER")
        .env_remove("BAKU_EXTENSIONS_PROJECT")
        .env("BAKU_RUNTIME_DIR", runtime_dir)
        .env("BAKU_SESSION", "schema-parity")
        .env("BAKU_DAEMON_BIN", runtime_dir.join("no-daemon"))
        .env("BA_CYCLES_WORKER", worker);
    cmd
}

fn ok(out: Output) -> Value {
    assert!(
        out.status.success(),
        "ba failed (status {:?}):\nstdout: {}\nstderr: {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).expect("valid JSON stdout")
}

fn run(runtime_dir: &Path, worker: &Path, args: &[&str]) -> Value {
    ok(ba(runtime_dir, worker).args(args).output().unwrap())
}

fn assert_schema_parity(cmd: &str, result: &Value) {
    let spec = ba_spec::SpecRegistry::find_command(cmd).expect("command spec");
    let errs = ba_spec::validate_params(result, &spec.result_schema);
    assert!(
        errs.is_empty(),
        "{cmd} output failed ba_spec result_schema: {errs:?}\n{result}"
    );
    let structured = ba_mcp::result::tool_result(&spec, result)["structuredContent"].clone();
    let mcp_errs = ba_spec::validate_params(&structured, &ba_mcp::tools::output_schema(&spec));
    assert!(
        mcp_errs.is_empty(),
        "{cmd} output failed ba_mcp outputSchema: {mcp_errs:?}\n{structured}"
    );
}

#[test]
fn cli_native_render_frame_and_sequence_match_legacy_schemas() {
    let worker_dir = tempfile::tempdir().unwrap();
    let runtime = tempfile::tempdir().unwrap();
    let dir = runtime.path();
    let worker = build_fake_worker(worker_dir.path());

    run(
        dir,
        &worker,
        &[
            "--native-strict",
            "session.reset",
            "--width",
            "32",
            "--height",
            "18",
        ],
    );
    run(
        dir,
        &worker,
        &[
            "--native-strict",
            "script",
            "--code",
            r#"
                ba.mesh.cube({name: "Box", size: 2});
                ba.camera.add({location: [0, -6, 2], rotation: [1.2, 0, 0], lens: 50});
                ba.light.add({type: "POINT", energy: 500, location: [2, -3, 4]});
            "#,
        ],
    );

    // 1. Native `render.frame` PNG includes complete `stats` matching disk pixels.
    let still_png = dir.join("still.png");
    let still_png_s = still_png.to_str().unwrap();
    let frame_png = run(
        dir,
        &worker,
        &[
            "--native-strict",
            "render.frame",
            "--samples",
            "2",
            "--device",
            "CPU",
            "--path",
            still_png_s,
        ],
    );
    assert_schema_parity("render.frame", &frame_png);
    assert_eq!(frame_png["width"], 32);
    assert_eq!(frame_png["height"], 18);
    assert_eq!(frame_png["camera"], "Camera");
    assert_eq!(frame_png["camera_source"], "scene");
    assert_eq!(frame_png["preset"], "scene");
    assert_eq!(frame_png["engine"], "CYCLES");
    assert_eq!(frame_png["device"], "CPU");
    assert_eq!(frame_png["samples"], 2);
    assert_eq!(frame_png["file_format"], "PNG");
    assert_eq!(frame_png["first_render_in_session"], true);
    let expected_stats =
        serde_json::to_value(ba_imaging::compute_image_stats(&still_png).unwrap()).unwrap();
    assert_eq!(frame_png["stats"], expected_stats);
    assert_eq!(frame_png["stats"]["width"], 32);
    assert_eq!(frame_png["stats"]["height"], 18);
    assert_eq!(frame_png["stats"]["is_blank"], false);

    // 2. Native `render.frame` OPEN_EXR includes `stats` + EXR window/sha256 metadata.
    let still_exr = dir.join("still.exr");
    let still_exr_s = still_exr.to_str().unwrap();
    let frame_exr = run(
        dir,
        &worker,
        &[
            "--native-strict",
            "render.frame",
            "--samples",
            "2",
            "--device",
            "CPU",
            "--path",
            still_exr_s,
        ],
    );
    assert_schema_parity("render.frame", &frame_exr);
    assert_eq!(frame_exr["file_format"], "OPEN_EXR");
    assert_eq!(frame_exr["first_render_in_session"], false);
    assert_eq!(frame_exr["stats"]["width"], 32);
    assert_eq!(frame_exr["stats"]["height"], 18);
    assert_eq!(frame_exr["stats"]["is_blank"], false);
    assert_eq!(frame_exr["dataWindow"], json!([0, 0, 31, 17]));
    assert_eq!(frame_exr["displayWindow"], json!([0, 0, 31, 17]));

    // 3. Native `render.sequence` compact returns 3-element `[width, height, percentage]`
    //    resolution (`[32, 18, 50]`) while writing 16x9 PNGs, and preserves caller params in `more`.
    let seq_compact_dir = dir.join("seq_compact");
    let seq_compact_s = seq_compact_dir.to_str().unwrap();
    let seq_compact = run(
        dir,
        &worker,
        &[
            "--native-strict",
            "render.sequence",
            "--out_dir",
            seq_compact_s,
            "--frame_start",
            "1",
            "--frame_end",
            "3",
            "--chunk_size",
            "2",
            "--samples",
            "2",
            "--percentage",
            "50",
            "--device",
            "CPU",
        ],
    );
    assert_schema_parity("render.sequence", &seq_compact);
    assert_eq!(seq_compact["resolution"], json!([32, 18, 50]));
    assert_eq!(seq_compact["frames_rendered"], 3);
    assert_eq!(seq_compact["frame_count"], 3);
    assert_eq!(seq_compact["chunk_size"], 2);
    assert!(seq_compact.get("frames").is_none());
    assert!(seq_compact.get("chunks").is_none());
    assert!(seq_compact["more"]["params"].get("width").is_none());
    assert!(seq_compact["more"]["params"].get("height").is_none());
    assert_eq!(seq_compact["more"]["params"]["detail"], true);
    let frame1 = image::open(seq_compact_dir.join("frame_0001.png")).unwrap();
    assert_eq!((frame1.width(), frame1.height()), (16, 9));

    // 4. Native `render.sequence` with `--detail true` emits schema-valid per-frame stats & chunks.
    let seq_detail_dir = dir.join("seq_detail");
    let seq_detail_s = seq_detail_dir.to_str().unwrap();
    let seq_detail = run(
        dir,
        &worker,
        &[
            "--native-strict",
            "render.sequence",
            "--out_dir",
            seq_detail_s,
            "--frame_start",
            "1",
            "--frame_end",
            "3",
            "--chunk_size",
            "2",
            "--samples",
            "2",
            "--percentage",
            "50",
            "--device",
            "CPU",
            "--detail",
            "true",
        ],
    );
    assert_schema_parity("render.sequence", &seq_detail);
    assert_eq!(seq_detail["resolution"], json!([32, 18, 50]));
    assert_eq!(seq_detail["frames"].as_array().unwrap().len(), 3);
    assert_eq!(seq_detail["chunks"].as_array().unwrap().len(), 2);
    for row in seq_detail["frames"].as_array().unwrap() {
        assert!(row["mean_luma"].is_number());
        assert!(row["clipped_pct"].is_number());
        assert_eq!(row["is_blank"], false);
    }

    let status = run(dir, &worker, &["status"]);
    assert_eq!(status["engine"], "ba-core");
    assert_eq!(status["libbaku_loaded"], false);
    assert_eq!(run(dir, &worker, &["session.shutdown"])["bye"], true);
}

#[test]
fn cli_native_render_respects_scene_settings_and_camera_metadata() {
    let worker_dir = tempfile::tempdir().unwrap();
    let runtime = tempfile::tempdir().unwrap();
    let dir = runtime.path();
    let worker = build_fake_worker(worker_dir.path());

    run(
        dir,
        &worker,
        &[
            "--native-strict",
            "script",
            "--code",
            r#"
                C.scene.render.resolution_x = 40;
                C.scene.render.resolution_y = 20;
                C.scene.render.resolution_percentage = 50;
                C.scene.frame_current = 5;
                C.scene.frame_start = 2;
                C.scene.frame_end = 4;
                ba.mesh.cube({name: "Box", size: 2});
                ba.camera.add({name: "HeroCam", location: [0, -6, 2], rotation: [1.2, 0, 0], lens: 50});
                ba.light.add({type: "POINT", energy: 500, location: [2, -3, 4]});
            "#,
        ],
    );

    // Directory path with trailing separator + scene resolution_percentage (50%) + frame_current (5).
    let stills_dir = format!(
        "{}{}",
        dir.join("stills").display(),
        std::path::MAIN_SEPARATOR
    );
    let scene_still = run(
        dir,
        &worker,
        &[
            "--native-strict",
            "render.frame",
            "--samples",
            "1",
            "--path",
            &stills_dir,
        ],
    );
    assert_schema_parity("render.frame", &scene_still);
    assert_eq!(scene_still["frame"], 5);
    assert_eq!(scene_still["width"], 20);
    assert_eq!(scene_still["height"], 10);
    assert_eq!(scene_still["stats"]["width"], 20);
    assert_eq!(scene_still["stats"]["height"], 10);
    assert_eq!(scene_still["camera"], "HeroCam");
    assert_eq!(scene_still["camera_source"], "scene");
    assert!(dir.join("stills").join("frame_0005.png").is_file());

    // Explicit width/height override on render.frame defaults percentage to 100% (matching ba-daemon).
    let override_png = dir.join("override.png");
    let override_still = run(
        dir,
        &worker,
        &[
            "--native-strict",
            "render.frame",
            "--width",
            "24",
            "--height",
            "12",
            "--samples",
            "1",
            "--camera",
            "HeroCam",
            "--path",
            override_png.to_str().unwrap(),
        ],
    );
    assert_schema_parity("render.frame", &override_still);
    assert_eq!(override_still["width"], 24);
    assert_eq!(override_still["height"], 12);
    assert_eq!(override_still["stats"]["width"], 24);
    assert_eq!(override_still["stats"]["height"], 12);
    assert_eq!(override_still["camera"], "HeroCam");
    assert_eq!(override_still["camera_source"], "override");

    // Sequence inherits scene [40, 20, 50] and frame range 2..=4.
    let seq_dir = dir.join("seq_scene");
    let seq = run(
        dir,
        &worker,
        &[
            "--native-strict",
            "render.sequence",
            "--out_dir",
            seq_dir.to_str().unwrap(),
            "--samples",
            "1",
        ],
    );
    assert_schema_parity("render.sequence", &seq);
    assert_eq!(seq["resolution"], json!([40, 20, 50]));
    assert_eq!(seq["frames_rendered"], 3);
    assert_eq!(seq["frame_count"], 3);
    let seq_img = image::open(seq_dir.join("frame_0002.png")).unwrap();
    assert_eq!((seq_img.width(), seq_img.height()), (20, 10));

    // Null scene.camera auto-selects first scene camera and sets auto_camera.
    run(
        dir,
        &worker,
        &[
            "--native-strict",
            "script",
            "--code",
            "C.scene.camera = null;",
        ],
    );
    let auto_png = dir.join("auto.png");
    let auto_still = run(
        dir,
        &worker,
        &[
            "--native-strict",
            "render.frame",
            "--samples",
            "1",
            "--path",
            auto_png.to_str().unwrap(),
        ],
    );
    assert_schema_parity("render.frame", &auto_still);
    assert_eq!(auto_still["camera"], "HeroCam");
    assert_eq!(auto_still["camera_source"], "override");
    assert_eq!(auto_still["auto_camera"], "HeroCam");

    assert_eq!(run(dir, &worker, &["session.shutdown"])["bye"], true);
}
