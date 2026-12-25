//! End-to-end CLI and MCP `ba_call` integration tests for `.cam.json` emission
//! (`ba render.frame`, `ba run --views ... --render ... --save ...`) and `ba spatial.lasso`
//! (both in an active `ba-core` session and standalone without a running `ba-daemon`).

use ba_mcp::McpServer;
use ba_mcp::client::{ClientError, RpcClient};
use ba_mcp::compact::CliOutput;
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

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
            let elapsed_ms = f64::from(spp) * 1.0;
            let shm = std::env::temp_dir()
                .join(format!("ba-fake-lasso-{}-{seq}.bin", std::process::id()));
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
                buf.extend_from_slice(&[
                    ((x * 19 + 40) % 220) as u8,
                    ((y * 17 + 50) % 220) as u8,
                    90,
                    255,
                ]);
            }
            for _ in 0..pixels {
                for f in [0.4f32, 0.3f32, 0.2f32, 1.0f32] {
                    buf.extend_from_slice(&f.to_le_bytes());
                }
            }
            File::create(&shm)
                .and_then(|mut f| f.write_all(&buf))
                .expect("write shm");
            let shm_str = json_escape(&shm.to_string_lossy());
            writeln!(
                stdout,
                "{{\"frame_seq\":{seq},\"revision\":{rev},\"samples_done\":{spp},\"width\":{w},\"height\":{h},\"denoised\":{},\"elapsed_ms\":{elapsed_ms},\"shm_path\":\"{shm_str}\",\"meshes\":0,\"shaders\":0,\"objects\":0,\"camera\":0}}",
                denoised != 0
            )
            .unwrap();
            stdout.flush().unwrap();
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
        .expect("compile fake worker");
    assert!(
        out.status.success(),
        "rustc failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    bin
}

fn ba_cmd(runtime_dir: &Path, worker: &Path, session: &str) -> Command {
    let mut cmd = Command::new(ba_bin());
    cmd.env_remove("BA_NATIVE")
        .env_remove("BA_DAEMON")
        .env_remove("BA_LEGACY_BLENDER")
        .env_remove("BAKU_EXTENSIONS_PROJECT")
        .env("BAKU_RUNTIME_DIR", runtime_dir)
        .env("BAKU_SESSION", session)
        .env("BAKU_DAEMON_BIN", runtime_dir.join("no-daemon"))
        .env("BA_CYCLES_WORKER", worker);
    cmd
}

fn run_ba(runtime_dir: &Path, worker: &Path, session: &str, args: &[&str]) -> Value {
    let out = ba_cmd(runtime_dir, worker, session)
        .args(args)
        .output()
        .expect("spawn ba");
    assert!(
        out.status.success(),
        "ba {:?} failed (code {:?}):\nstdout: {}\nstderr: {}",
        args,
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).expect("JSON output")
}

struct NoDaemonRpc;
impl RpcClient for NoDaemonRpc {
    fn call(&mut self, method: &str, _params: Value) -> Result<Value, ClientError> {
        Err(ClientError::new("NO_DAEMON", format!("unexpected RPC {method}")))
    }
    fn close(&mut self) {}
}

#[test]
fn cli_render_frame_ba_run_views_and_ba_call_spatial_lasso_work_without_daemon() {
    let worker_dir = tempfile::tempdir().unwrap();
    let runtime = tempfile::tempdir().unwrap();
    let work = tempfile::tempdir().unwrap();
    let rt = runtime.path();
    let wd = work.path();
    let worker = build_fake_worker(worker_dir.path());

    // 1. Active ba-core CLI session: build a 2m cube at origin + front camera at (0, -6, 0),
    //    render hero.png via `ba render.frame`, verify hero.png.cam.json, then run `ba spatial.lasso`
    //    directly against the active unsaved session!
    run_ba(
        rt,
        &worker,
        "lasso-live",
        &["--native-strict", "session.reset", "--width", "200", "--height", "200"],
    );
    run_ba(
        rt,
        &worker,
        "lasso-live",
        &[
            "--native-strict",
            "script",
            "--code",
            r#"
                ba.mesh.cube({name: "LiveBox", size: 2, location: [0, 0, 0]});
                ba.camera.add({name: "FrontCam", location: [0, -6, 0], rotation: [Math.PI / 2, 0, 0], lens: 50});
                ba.light.add({type: "POINT", energy: 400, location: [2, -4, 3]});
            "#,
        ],
    );
    let hero_png = wd.join("hero.png");
    run_ba(
        rt,
        &worker,
        "lasso-live",
        &[
            "--native-strict",
            "render.frame",
            "--samples",
            "1",
            "--device",
            "CPU",
            "--path",
            hero_png.to_str().unwrap(),
        ],
    );
    let hero_cam_file = wd.join("hero.png.cam.json");
    assert!(hero_cam_file.is_file(), "ba render.frame must emit hero.png.cam.json");
    let hero_cam: Value = serde_json::from_slice(&fs::read(&hero_cam_file).unwrap()).unwrap();
    assert_eq!(hero_cam["version"], 1);
    assert_eq!(hero_cam["width"], 200);
    assert_eq!(hero_cam["height"], 200);
    assert_eq!(hero_cam["panels"][0]["name"], "FrontCam");
    assert_eq!(hero_cam["panels"][0]["projection"], "perspective");

    let live_lasso = run_ba(
        rt,
        &worker,
        "lasso-live",
        &[
            "--native-strict",
            "spatial.lasso",
            "--image",
            hero_png.to_str().unwrap(),
            "--rect",
            "[0.45, 0.45, 0.55, 0.55]",
            "--note",
            "inspect front face",
        ],
    );
    assert_eq!(live_lasso["hit"], true);
    assert_eq!(live_lasso["hit_objects"][0]["name"], "LiveBox");
    let live_prompt = live_lasso["agent_prompt"].as_str().unwrap();
    assert!(
        live_prompt.contains("Objects: LiveBox (100.0% of lasso rays, 100.0% hit share)"),
        "{live_prompt}"
    );
    assert!(live_prompt.contains("
Surface Hit Center: ["), "{live_prompt}");
    assert!(live_prompt.contains("
Surface Hit BBox: min ["), "{live_prompt}");
    let center = live_lasso["center"].as_array().unwrap();
    assert!((center[0].as_f64().unwrap() - 0.0).abs() < 1e-3);
    assert!((center[1].as_f64().unwrap() - (-1.0)).abs() < 1e-3);
    assert!((center[2].as_f64().unwrap() - 0.0).abs() < 1e-3);
    run_ba(rt, &worker, "lasso-live", &["session.shutdown"]);

    // 2. `ba run --views four_angles --render sheet.png --save scene.blend` emits multi-panel
    //    `sheet.png.cam.json` with exact 2x2 tile rects (gutter 4px) and scene_path!
    let script_path = wd.join("build.js");
    fs::write(
        &script_path,
        r#"
        ba.mesh.cube({name: "RunCube", size: 2, location: [0, 0, 0]});
        ba.light.add({type: "POINT", energy: 500, location: [3, -4, 5]});
        "#,
    )
    .unwrap();
    let sheet_png = wd.join("sheet.png");
    let saved_blend = wd.join("scene.blend");
    run_ba(
        rt,
        &worker,
        "ephemeral",
        &[
            "run",
            script_path.to_str().unwrap(),
            "--views",
            "four_angles",
            "--size",
            "120x120",
            "--spp",
            "1",
            "--no-denoise",
            "--device",
            "CPU",
            "--render",
            sheet_png.to_str().unwrap(),
            "--save",
            saved_blend.to_str().unwrap(),
        ],
    );
    let sheet_cam_file = wd.join("sheet.png.cam.json");
    assert!(sheet_cam_file.is_file(), "ba run --views must emit sheet.png.cam.json");
    let sheet_cam: Value = serde_json::from_slice(&fs::read(&sheet_cam_file).unwrap()).unwrap();
    assert_eq!(sheet_cam["version"], 1);
    assert_eq!(sheet_cam["width"], 244);
    assert_eq!(sheet_cam["height"], 244);
    assert_eq!(
        sheet_cam["scene_path"],
        json!(saved_blend.to_string_lossy())
    );
    let panels = sheet_cam["panels"].as_array().unwrap();
    assert_eq!(panels.len(), 4);
    assert_eq!(panels[0]["name"], "hero");
    assert_eq!(panels[0]["rect_px"], json!([0, 0, 120, 120]));
    assert_eq!(panels[1]["name"], "front");
    assert_eq!(panels[1]["rect_px"], json!([124, 0, 120, 120]));
    assert_eq!(panels[2]["name"], "right");
    assert_eq!(panels[2]["rect_px"], json!([0, 124, 120, 120]));
    assert_eq!(panels[3]["name"], "top_iso");
    assert_eq!(panels[3]["rect_px"], json!([124, 124, 120, 120]));

    // 3. Standalone `ba --no-start spatial.lasso` with NO session at all (in a fresh runtime dir):
    //    auto-discovers sheet.png.cam.json + scene_path and hits "front" (panel 1) vs "right" (panel 2)!
    let fresh_rt = tempfile::tempdir().unwrap();
    let front_hit = run_ba(
        fresh_rt.path(),
        &worker,
        "none",
        &[
            "--no-start",
            "spatial.lasso",
            "--image",
            sheet_png.to_str().unwrap(),
            "--polygon_px",
            "[[174, 50], [194, 50], [194, 70], [174, 70]]",
        ],
    );
    assert_eq!(front_hit["hit"], true);
    assert_eq!(front_hit["panel"], "front");
    assert_eq!(front_hit["hit_objects"][0]["name"], "RunCube");

    let right_hit = run_ba(
        fresh_rt.path(),
        &worker,
        "none",
        &[
            "--no-start",
            "spatial.lasso",
            "--image",
            sheet_png.to_str().unwrap(),
            "--polygon_px",
            "[[50, 174], [70, 174], [70, 194], [50, 194]]",
        ],
    );
    assert_eq!(right_hit["hit"], true);
    assert_eq!(right_hit["panel"], "right");
    assert_eq!(right_hit["hit_objects"][0]["name"], "RunCube");
    assert_ne!(
        front_hit["normal"], right_hit["normal"],
        "front and right contact-sheet panels must resolve distinct 3D surface normals"
    );

    // 4. Verify `ba_call("spatial.lasso", ...)` through real `ba_mcp::McpServer` executes `ba`
    //    and auto-attaches `out_crop` PNG via `out_path`!
    let rt_for_mcp = fresh_rt.path().to_path_buf();
    let worker_for_mcp = worker.clone();
    let mut mcp = McpServer::new(Box::new(NoDaemonRpc));
    mcp.set_cli_exec(Arc::new(move |args, _stdin, cwd| {
        let mut c = ba_cmd(&rt_for_mcp, &worker_for_mcp, "mcp-sessionless");
        c.args(args);
        if let Some(d) = cwd {
            c.current_dir(d);
        }
        let out = c.output().map_err(|e| e.to_string())?;
        Ok(CliOutput {
            exit: out.status.code().unwrap_or(1),
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        })
    }));
    let _ = mcp
        .handle_message(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": ba_mcp::DEFAULT_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "lasso-test", "version": "1"}
            }
        }))
        .unwrap();

    let mcp_crop = wd.join("mcp_crop.png");
    let mcp_reply = mcp
        .handle_message(json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "ba_call",
                "arguments": {
                    "command": "spatial.lasso",
                    "root": wd,
                    "params": {
                        "image": "sheet.png",
                        "polygon_px": [[174, 50], [194, 50], [194, 70], [174, 70]],
                        "out_crop": "mcp_crop.png",
                        "note": "dent on front panel"
                    }
                }
            }
        }))
        .unwrap();
    assert_eq!(mcp_reply["result"]["isError"], false, "{mcp_reply}");
    let blocks = mcp_reply["result"]["content"].as_array().unwrap();
    assert_eq!(
        blocks.len(),
        2,
        "ba_call must return JSON text + auto-attached out_crop PNG image: {mcp_reply}"
    );
    assert_eq!(blocks[0]["type"], "text");
    assert_eq!(blocks[1]["type"], "image");
    assert_eq!(blocks[1]["mimeType"], "image/png");
    assert!(mcp_crop.is_file());
    let parsed_payload: Value =
        serde_json::from_str(blocks[0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(parsed_payload["hit"], true);
    assert_eq!(parsed_payload["panel"], "front");
}

#[allow(dead_code)]
fn ba_bin() -> std::path::PathBuf {
    std::env::var_os("BAKU_TEST_BA_BIN")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("BAKU_BIN").filter(|v| !v.is_empty()))
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_BIN_EXE_ba")))
}
