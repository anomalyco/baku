//! End-to-end remote-run coverage: real Blood compilation + snow bake sealing
//! through `ba-daemon --remote-run-child`, linked assets + pure-Blood ABI v3
//! extensions, and the isolated three-pod `--cloud-only` CLI workflow.

use ba_commands::remote_bundle::{PackInput, pack_input_bundle};
use ba_protocol::farm::remote_run::{
    EntryMode, RemoteRunChildReq, RemoteRunChildResp, RemoteRunSpec, read_child_frame_sync,
};
use ba_protocol::farm::sim_bundle::SimIndex;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::io::{BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::time::{Duration, Instant};

mod common;

fn daemon_bin() -> PathBuf {
    common::daemon_bin()
}

fn ba_bin() -> PathBuf {
    let daemon = daemon_bin();
    let dir = daemon.parent().expect("ba-daemon path parent");
    let candidate = dir.join(if cfg!(windows) { "ba.exe" } else { "ba" });
    assert!(
        candidate.is_file(),
        "missing ba sibling of ba-daemon at {}; build with cargo build -p ba-cli -p ba-daemon",
        candidate.display()
    );
    candidate
}

fn cycles_worker_ready() -> bool {
    if std::env::var_os("BA_CYCLES_WORKER")
        .filter(|v| !v.is_empty())
        .is_some_and(|v| Path::new(&v).is_file())
    {
        return true;
    }
    ba_core::cycles_live::discover_worker(&[]).is_ok()
}

fn real_blood() -> Option<PathBuf> {
    ba_commands::blood_compile::discover_blood().ok()
}

fn sha256(bytes: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize().into()
}

fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn write(path: &Path, bytes: impl AsRef<[u8]>) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("create parent");
    }
    std::fs::write(path, bytes).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
}

fn blend_object_names(blend_bytes: &[u8]) -> Vec<String> {
    let blend = ba_blend::Blend::parse(blend_bytes)
        .unwrap_or_else(|e| panic!("sealed .blend does not parse: {e}"));
    blend.ids("OB").map(|o| o.id_name().to_owned()).collect()
}

/// Strip any trailing `BALINK01` linked-asset container and `BASIM001` sim
/// trailer, returning the exact base `.blend` stream.
fn base_blend_bytes(sealed: &[u8]) -> &[u8] {
    let linked = ba_protocol::farm::linked::Index::parse(sealed)
        .expect("valid linked index")
        .map(|i| i.scene_len)
        .unwrap_or(sealed.len());
    let scene = &sealed[..linked.min(sealed.len())];
    if let Ok(Some((sim, _))) = SimIndex::parse_from_scene(scene) {
        return &scene[..sim.blend.min(scene.len())];
    }
    scene
}

fn mean_luma(path: &Path) -> (f64, (u32, u32)) {
    let img = image::open(path)
        .unwrap_or_else(|e| panic!("open {}: {e}", path.display()))
        .to_rgba8();
    let mut sum = 0.0f64;
    let mut count = 0u64;
    for p in img.pixels() {
        sum += 0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2]);
        count += 1;
    }
    (sum / count.max(1) as f64, img.dimensions())
}

struct ChildWrap {
    child: Child,
    stdin: Option<ChildStdin>,
    rx: Receiver<Result<RemoteRunChildResp, String>>,
    stderr_path: PathBuf,
}

impl ChildWrap {
    fn spawn(workspace: &Path, runtime: &Path, session: &str, extra_env: &[(&str, &Path)]) -> Self {
        let project = workspace.join("project");
        std::fs::create_dir_all(&project).unwrap();
        std::fs::create_dir_all(workspace.join("scratch")).unwrap();
        std::fs::create_dir_all(runtime).unwrap();
        let stderr_path = workspace.join("child.stderr");
        let stderr = std::fs::File::create(&stderr_path).unwrap();
        let mut cmd = Command::new(daemon_bin());
        cmd.arg("--remote-run-child")
            .current_dir(&project)
            .env("BA_REMOTE_RUN_SESSION", session)
            .env("BA_REMOTE_RUN_WORKSPACE", workspace)
            .env("BA_REMOTE_RUN_DEVICE", "CPU")
            .env("BA_REMOTE_RUN_RUNTIME", runtime)
            .env("BAKU_FARM_ASSET_ROOT", &project)
            .env("BA_CYCLES_PRIVATE_SLOTS", "1")
            .env_remove("BAKU_JOIN_TOKEN")
            .env_remove("BAKU_TOKEN")
            .env_remove("BAKU_REQUIRE_CHECKPOINT");
        if let Ok(worker) = std::env::var("BA_CYCLES_WORKER") {
            cmd.env("BA_CYCLES_WORKER", worker);
        }
        if let Ok(blood) = std::env::var("BLOOD") {
            cmd.env("BLOOD", blood);
        }
        for (k, v) in extra_env {
            cmd.env(k, v);
        }
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::from(stderr));
        let mut child = cmd.spawn().expect("spawn ba-daemon --remote-run-child");
        let stdin = child.stdin.take().expect("child stdin");
        let stdout = child.stdout.take().expect("child stdout");
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            loop {
                match read_child_frame_sync(&mut reader) {
                    Ok(Some(body)) => {
                        let decoded = RemoteRunChildResp::decode_body(&body)
                            .map_err(|e| format!("decode BRRC0001 response: {e}"));
                        if tx.send(decoded).is_err() {
                            break;
                        }
                    }
                    Ok(None) => break,
                    Err(e) => {
                        let _ = tx.send(Err(format!("read BRRC0001 frame: {e}")));
                        break;
                    }
                }
            }
        });
        Self {
            child,
            stdin: Some(stdin),
            rx,
            stderr_path,
        }
    }

    fn send(&mut self, req: &RemoteRunChildReq) {
        let frame = req.encode_frame().expect("encode BRRC0001 request");
        let stdin = self.stdin.as_mut().expect("child stdin open");
        stdin
            .write_all(&frame)
            .and_then(|_| stdin.flush())
            .expect("write BRRC0001 request");
    }

    fn run(&mut self, bundle: &Path, out_scene: &Path) -> (Vec<u8>, RemoteRunChildResp) {
        self.send(&RemoteRunChildReq::Run {
            bundle_path: bundle.to_string_lossy().into_owned(),
            out_scene_path: out_scene.to_string_lossy().into_owned(),
        });
        let mut stages = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(180);
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            let msg = self
                .rx
                .recv_timeout(remaining)
                .unwrap_or_else(|e| panic!("no child response: {e}; stderr={}", self.stderr()));
            match msg.unwrap_or_else(|e| panic!("{e}; stderr={}", self.stderr())) {
                RemoteRunChildResp::Progress { stage, .. } => stages.push(stage),
                done @ (RemoteRunChildResp::Done { .. } | RemoteRunChildResp::Error(_)) => {
                    return (stages, done);
                }
            }
        }
    }

    fn stderr(&self) -> String {
        std::fs::read_to_string(&self.stderr_path).unwrap_or_default()
    }

    fn shutdown(mut self) {
        if let Ok(frame) = RemoteRunChildReq::Shutdown.encode_frame()
            && let Some(mut stdin) = self.stdin.take()
        {
            let _ = stdin.write_all(&frame);
            let _ = stdin.flush();
        }
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            match self.child.try_wait().expect("poll child") {
                Some(status) => {
                    assert!(
                        status.success(),
                        "remote-run child exited with {status}: {}",
                        self.stderr()
                    );
                    return;
                }
                None if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(25));
                }
                None => {
                    let _ = self.child.kill();
                    let _ = self.child.wait();
                    panic!(
                        "remote-run child did not shut down cleanly: {}",
                        self.stderr()
                    );
                }
            }
        }
    }
}

impl Drop for ChildWrap {
    fn drop(&mut self) {
        if matches!(self.child.try_wait(), Ok(None)) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

fn wait_done(
    resp: RemoteRunChildResp,
    stderr: impl Fn() -> String,
) -> (ba_protocol::farm::remote_run::RemoteSceneMeta, String) {
    match resp {
        RemoteRunChildResp::Done {
            meta,
            stdout,
            artifact_hash,
            ..
        } => {
            assert!(!artifact_hash.is_empty(), "missing artifact hash");
            eprintln!(
                "[remote-child] meta: raw={} blend={} sim={} sim_bundle={} frames={:?} stdout={:?}",
                meta.raw_scene_len,
                meta.blend_bytes,
                meta.sim_bytes,
                meta.has_sim_bundle,
                meta.packed_frames,
                stdout
            );
            (*meta, stdout)
        }
        RemoteRunChildResp::Error(err) => panic!(
            "remote-run child error {}: {} (hint: {}; stdout: {:?}); stderr={}",
            err.error_code,
            err.message,
            err.hint,
            err.stdout,
            stderr()
        ),
        RemoteRunChildResp::Progress { stage, .. } => {
            panic!("unexpected progress stage {stage} while waiting for Done")
        }
    }
}

#[test]
fn remote_run_child_compiles_blood_snow_bake_and_warm_edit() {
    if !cycles_worker_ready() {
        eprintln!(
            "skipping remote_run_child_compiles_blood_snow_bake_and_warm_edit: BA_CYCLES_WORKER not configured"
        );
        return;
    }
    if real_blood().is_none() {
        eprintln!(
            "skipping remote_run_child_compiles_blood_snow_bake_and_warm_edit: blood compiler not found"
        );
        return;
    }
    let root = common::root("rr-snow");
    let project = root.join("project");
    let script = project.join("shots/s01/main.blood");
    write(
        &script,
        r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let tag = baku.arg_str("tag", "none")
    std.sys.Stdio.write_out(std.bytes.of_str("SNOW_BAKE tag=${tag}\n")) ?? ()
    s.fps(24u32)?
    s.sky(0.01, 0.01, 0.02)?
    let dark = s.material("DarkFloor", baku.pbr(0.01, 0.01, 0.01, 0.0, 0.95))?
    let _ = s.box("Floor", 4.0, 4.0, 0.1)?.at(0.0, 0.0, -0.05)?.mat(dark)?
    let _ = s.light(baku.area(250.0, 1.5).at(0.0, -1.2, 2.2).look_at(0.0, 0.0, 0.35))?
    let _ = s.snow(baku.Snow {
        materials: [baku.snow_powder()],
        cell: 0.016,
        min: [-0.6, -0.4, -0.02],
        max: [0.6, 0.4, 0.6],
        last_frame: 4u32,
        solids: [baku.SnowSolid.plane_z(0.0).with_grip(0.6, 200.0)],
        volumes: [baku.SnowVolume.ball([-0.3, 0.0, 0.38], 0.18).velocity([3.2, 0.0, -2.5]).rest(false)],
        couple_liquid: false,
    })?
    s.shot(baku.Shot {
        frame: 0,
        name: "Main",
        camera: baku.camera(35.0).at(0.0, -2.0, 0.55).look_at(0.0, 0.0, 0.35),
    })?
}
"#,
    );

    let bundle = root.join("snow.brrb");
    let packed = pack_input_bundle(PackInput {
        script: script.to_str().unwrap(),
        inline_code: None,
        work_cwd: &project,
        asset_root: Some(&project),
        inputs: &[],
        spec: RemoteRunSpec {
            session_id: "snow-e2e".into(),
            keep_session: true,
            reset: true,
            args: vec![("tag".into(), "probe".into())],
            frames: vec![0, 1, 2, 3, 4],
            width: Some(160),
            height: Some(120),
            samples: Some(4),
            engine: Some("CYCLES".into()),
            ..Default::default()
        },
        out_path: &bundle,
    })
    .expect("pack snow input bundle");
    assert!(packed.files.iter().any(|f| f == "shots/s01/main.blood"));
    assert!(packed.bundle_bytes > 0);

    let workspace = root.join("child-ws");
    let runtime = root.join("child-rt");
    let child_home = root.join("child-home");
    let child_cache = root.join("child-cache");
    std::fs::create_dir_all(&child_home).unwrap();
    std::fs::create_dir_all(&child_cache).unwrap();
    let mut child = ChildWrap::spawn(
        &workspace,
        &runtime,
        "snow-e2e",
        &[
            ("HOME", child_home.as_path()),
            ("XDG_CACHE_HOME", child_cache.as_path()),
        ],
    );
    let pid_before = child.child.id();
    let out1 = root.join("snow-1.scene");
    let (stages, resp) = child.run(&bundle, &out1);
    assert!(
        stages.contains(&ba_protocol::farm::remote_run::RemoteRunStage::Compiling.code())
            && stages.contains(&ba_protocol::farm::remote_run::RemoteRunStage::Packing.code()),
        "missing expected progress stages: {stages:?}"
    );
    let stderr_path = child.stderr_path.clone();
    let (meta1, stdout1) = wait_done(resp, || {
        std::fs::read_to_string(&stderr_path).unwrap_or_default()
    });
    assert_eq!(stdout1, "SNOW_BAKE tag=probe\n", "stdout/args mismatch");
    let sealed1 = std::fs::read(&out1).expect("sealed snow scene");
    assert!(
        sealed1.starts_with(b"BLENDER") || sealed1.starts_with(&[0x28, 0xb5, 0x2f, 0xfd]),
        "sealed scene is neither raw nor zstd-compressed .blend"
    );
    assert!(
        sealed1.ends_with(b"BASIM001"),
        "sealed scene lacks BASIM001 footer"
    );
    assert_eq!(
        meta1.raw_scene_len as usize,
        sealed1.len(),
        "raw_scene_len mismatch"
    );
    assert_eq!(
        meta1.raw_scene_sha256,
        sha256(&sealed1),
        "raw scene sha256 mismatch"
    );
    assert!(meta1.has_sim_bundle, "snow scene must carry a sim bundle");
    assert!(meta1.sim_bytes > 0, "sim_bytes must be positive");
    assert!(
        meta1.sim_bytes >= 1024 * 1024,
        "snow BASIM001 payload must exceed 1 MiB, got {} bytes",
        meta1.sim_bytes
    );
    assert_eq!(meta1.width, 160);
    assert_eq!(meta1.height, 120);
    assert_eq!(meta1.samples, 4);
    assert_eq!(meta1.packed_frames, vec![0, 1, 2, 3, 4]);
    let (sim, payload_end) = SimIndex::parse_from_scene(&sealed1)
        .expect("parse BASIM001")
        .expect("BASIM001 present");
    assert!(!sim.snow_tracks.is_empty(), "expected snow tracks");
    assert!(!sim.snow_chunks.is_empty(), "expected snow chunks");
    assert_eq!(sim.blend, meta1.blend_bytes as usize);
    assert!(payload_end <= sealed1.len());
    let bytes1 = base_blend_bytes(&sealed1);
    let names1 = blend_object_names(bytes1);
    assert!(
        names1.iter().any(|n| n == "Floor"),
        "missing Floor: {names1:?}"
    );
    assert!(
        !names1.iter().any(|n| n == "WarmBox"),
        "warm object already present"
    );

    // Warm incremental edit: must reuse the same child process and preserve the scene.
    let warm_code = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    std.sys.Stdio.write_out(std.bytes.of_str("WARM_EDIT_OK\n")) ?? ()
    let floor = s.object("Floor")?
    let _ = floor.at(0.0, 0.0, -0.25)?
    let _ = s.box("WarmBox", 0.4, 0.4, 0.4)?.at(0.0, 0.0, 0.25)?
}
"#;
    let warm_bundle = root.join("warm.brrb");
    let packed2 = pack_input_bundle(PackInput {
        script: "-",
        inline_code: Some(warm_code),
        work_cwd: &project,
        asset_root: Some(&project),
        inputs: &[],
        spec: RemoteRunSpec {
            session_id: "snow-e2e".into(),
            keep_session: true,
            reset: false,
            entry_mode: EntryMode::Code,
            args: vec![("step".into(), "warm".into())],
            frames: vec![0, 1, 2, 3, 4],
            width: Some(160),
            height: Some(120),
            samples: Some(4),
            engine: Some("CYCLES".into()),
            ..Default::default()
        },
        out_path: &warm_bundle,
    })
    .expect("pack warm edit bundle");
    assert_eq!(packed2.spec.entry_mode, EntryMode::Code);
    assert!(packed2.files.is_empty());

    let out2 = root.join("snow-2.scene");
    let (_, resp2) = child.run(&warm_bundle, &out2);
    let (meta2, stdout2) = wait_done(resp2, || {
        std::fs::read_to_string(&stderr_path).unwrap_or_default()
    });
    assert_eq!(stdout2, "WARM_EDIT_OK\n");
    assert!(
        matches!(child.child.try_wait(), Ok(None)),
        "warm child exited early"
    );
    assert_eq!(child.child.id(), pid_before, "warm child process changed");
    let sealed2 = std::fs::read(&out2).expect("warm sealed scene");
    assert_eq!(meta2.raw_scene_len as usize, sealed2.len());
    assert_eq!(meta2.raw_scene_sha256, sha256(&sealed2));
    assert_ne!(meta1.raw_scene_sha256, meta2.raw_scene_sha256);
    assert!(
        meta2.has_sim_bundle && meta2.sim_bytes > 0,
        "warm edit must preserve baked snow"
    );
    let bytes2 = base_blend_bytes(&sealed2);
    let names2 = blend_object_names(bytes2);
    assert!(
        names2.iter().any(|n| n == "Floor"),
        "warm edit lost Floor: {names2:?}"
    );
    assert!(
        names2.iter().any(|n| n == "WarmBox"),
        "warm edit missing WarmBox: {names2:?}"
    );
    eprintln!(
        "[test1] first: raw={} blend={} sim={} sha256={}; warm: raw={} blend={} sim={} sha256={}",
        meta1.raw_scene_len,
        meta1.blend_bytes,
        meta1.sim_bytes,
        hex(&meta1.raw_scene_sha256),
        meta2.raw_scene_len,
        meta2.blend_bytes,
        meta2.sim_bytes,
        hex(&meta2.raw_scene_sha256)
    );
    child.shutdown();
    let _ = std::fs::remove_dir_all(&root);
}

fn extension_toml() -> &'static str {
    r#"[extension]
schema = "baku.extension/2"
id = "baku.pure_ext"
version = "1.0.0"
name = "Pure Blood E2E Extension"
summary = "Minimal pure-Blood ABI v3 extension returning a marker"

[native]
abi_version = 3
library = "baku_pure_ext"

[capabilities]
ops = ["baku.pure_ext.marker"]

[blood]
package = "baku_pure_ext"
path = "blood"
"#
}

fn extension_source() -> &'static str {
    r##"namespace baku_pure_ext

pub const OK: i32 = 0i32

pub extern service HostRaw {
    @indirect fn lookup(fp: u64, name: [u8]) -> u64;
    @indirect fn reg_meta(fp: u64, reg_ctx: u64, ext_id: [u8], version: [u8], name: [u8], summary: [u8], ext_ctx: u64) -> i32;
    @indirect fn reg_op(fp: u64, reg_ctx: u64, name: [u8], doc: [u8], req_schema_tag: u32, resp_schema_tag: u32, flags: u32, call: u64) -> i32;
    @indirect fn buf_clear(fp: u64, buf: u64) -> i32;
    @indirect fn buf_write(fp: u64, buf: u64, data: [u8]) -> i32;
}

pub extern service SelfSyms {
    @c_symbol("baku_pure_ext_marker")
    fn marker_sym() -> std.ffi.CFn<fn(u64, u64, [u8], u64) -> i32>;
}

@derive(Copy)
pub struct Addrs {
    pub buf_clear: u64
    pub buf_write: u64
}

priv fn lookup_addr(host_lookup: u64, name: str) -> u64 needs { HostRaw, std.Unsafe } {
    let nb = std.bytes.of_str(name)
    HostRaw.lookup(host_lookup, nb.view_of())
}

priv fn get_addrs(ctx: u64) -> Option<Addrs> {
    loop (tries: u64 = 0u64) {
        let got = std.hot.try_with_box<Addrs, Addrs>(ctx, |a| -> Addrs { a })
        if got is .Some(a) {
            return .Some(a)
        }
        if tries >= 1000000u64 {
            return .None
        }
        continue(tries + 1u64)
    }
}

priv fn marker_impl(ctx: u64, out: u64) -> i32 needs { HostRaw, std.Unsafe } {
    let a = get_addrs(ctx) ?? return 2i32
    let st = HostRaw.buf_clear(a.buf_clear, out)
    if st != OK { return st }
    let marker: [u8] = [69u8, 120u8, 116u8, 66u8, 108u8, 111u8, 111u8, 100u8, 66u8, 111u8, 120u8]
    HostRaw.buf_write(a.buf_write, out, marker)
}

@export("baku_pure_ext_marker")
pub fn baku_pure_ext_marker(ctx: u64, scene: u64, req: [u8], out: u64) -> i32 {
    provide { std.Unsafe } {
        provide { HostRaw } {
            marker_impl(ctx, out)
        }
    }
}

@export("ba_ext_init_blood")
pub fn ba_ext_init_blood(abi_version: u32, assets_dir: [u8], host_lookup: u64, reg_ctx: u64) -> i32 {
    provide { std.Unsafe } {
        provide { HostRaw, SelfSyms } {
            if abi_version != 3u32 { return 1i32 }
            let f_meta = lookup_addr(host_lookup, "ba_ext_reg_meta")
            let f_op = lookup_addr(host_lookup, "ba_ext_reg_op")
            let f_clear = lookup_addr(host_lookup, "ba_ext_buf_clear")
            let f_write = lookup_addr(host_lookup, "ba_ext_buf_write")
            if f_meta == 0u64 || f_op == 0u64 || f_clear == 0u64 || f_write == 0u64 { return 1i32 }
            let h = 0u64
            match move std.hot.try_box_new_shared<Addrs>(Addrs { buf_clear: f_clear, buf_write: f_write }) {
                .Ok(v) => { h = v },
                .Err(b) => { return 2i32 }
            }
            let st = HostRaw.reg_meta(f_meta, reg_ctx, "baku.pure_ext", "1.0.0", "Pure Blood E2E Extension", "Minimal pure-Blood ABI v3 extension returning a marker", h)
            if st != OK { return st }
            let st = HostRaw.reg_op(f_op, reg_ctx, "baku.pure_ext.marker", "Return ExtBloodBox marker bytes.", 0u32, 0u32, 0u32, SelfSyms.marker_sym().raw())
            if st != OK { return st }
            OK
        }
    }
}
"##
}

fn run_ba_env(
    node_root: &Path,
    home_blood_override: Option<&str>,
    cwd: &Path,
    args: &[&str],
    stdin_data: Option<&str>,
) -> std::process::Output {
    let cfg = node_root.join("cfg");
    let config = cfg.join("baku").join("config.json");
    let policy = cfg.join("baku").join("farm-policy.json");
    write(&config, br#"{"farm":true,"tasks":true,"gpu":false}"#);
    write(
        &policy,
        br#"{"loopback":true,"relay":false,"mdns":false,"device":"CPU"}"#,
    );
    let mut cmd = Command::new(ba_bin());
    cmd.args(args)
        .current_dir(cwd)
        .env_clear()
        .stdin(if stdin_data.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for key in [
        "PATH",
        "LD_LIBRARY_PATH",
        "DYLD_LIBRARY_PATH",
        "SystemRoot",
        "WINDIR",
    ] {
        if let Some(v) = std::env::var_os(key) {
            cmd.env(key, v);
        }
    }
    for (key, sub) in [
        ("HOME", "home"),
        ("XDG_CONFIG_HOME", "cfg"),
        ("XDG_CACHE_HOME", "cache"),
        ("BAKU_RUNTIME_DIR", "rt"),
        ("BAKU_STATE_DIR", "state"),
        ("TMPDIR", "tmp"),
        ("TEMP", "tmp"),
        ("TMP", "tmp"),
    ] {
        let path = node_root.join(sub);
        std::fs::create_dir_all(&path).unwrap();
        cmd.env(key, path);
    }
    cmd.env("BAKU_CONFIG", &config);
    cmd.env("BAKU_DAEMON_BIN", daemon_bin());
    cmd.env("BAKU_GPU", "0");
    cmd.env("BAKU_TASKS", "false");
    cmd.env("CUDA_VISIBLE_DEVICES", "");
    cmd.env("HIP_VISIBLE_DEVICES", "");
    cmd.env("ROCR_VISIBLE_DEVICES", "");
    if let Some(worker) = std::env::var_os("BA_CYCLES_WORKER") {
        cmd.env("BA_CYCLES_WORKER", worker);
    }
    let blood = real_blood().expect("blood compiler for worker nodes");
    cmd.env(
        "BLOOD",
        home_blood_override.unwrap_or(blood.to_str().unwrap()),
    );
    if let Some(data) = stdin_data {
        let mut child = cmd.spawn().expect("spawn ba");
        child
            .stdin
            .take()
            .unwrap()
            .write_all(data.as_bytes())
            .unwrap();
        child.wait_with_output().expect("wait ba")
    } else {
        cmd.output().expect("run ba")
    }
}

fn seed_linked_project(root: &Path, studio: &Path) -> PathBuf {
    // 1. leaf.blend in assets/sub, 2. master.blend with a relative //sub/leaf.blend link.
    let author = root.join("author");
    let leaf_script = author.join("leaf.blood");
    write(
        &leaf_script,
        r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("LeafMesh", 0.4, 0.4, 0.4)?.at(0.0, 0.0, 0.2)?
    s.save_blend_ex("leaf.blend", baku.SaveBlendOptions {})?
}
"#,
    );
    let leaf_dir = studio.join("assets/sub");
    std::fs::create_dir_all(&leaf_dir).unwrap();
    let out = run_ba_env(
        &root.join("author-leaf"),
        None,
        &leaf_dir,
        &["run", leaf_script.to_str().unwrap(), "--json", "--no-qa"],
        None,
    );
    assert!(
        out.status.success(),
        "author leaf failed: {} {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(leaf_dir.join("leaf.blend").is_file());

    let master_script = author.join("master.blood");
    write(
        &master_script,
        r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("Hero", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.5)?
    s.save_blend_ex("master.blend", baku.SaveBlendOptions {})?
}
"#,
    );
    let assets_dir = studio.join("assets");
    let out = run_ba_env(
        &root.join("author-master"),
        None,
        &assets_dir,
        &["run", master_script.to_str().unwrap(), "--json", "--no-qa"],
        None,
    );
    assert!(
        out.status.success(),
        "author master failed: {} {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let master = assets_dir.join("master.blend");
    assert!(master.is_file());

    // 3. Load leaf into master with link+override and relative storage (`//sub/leaf.blend`).
    let seed_root = root.join("author-seed");
    let master_s = master.to_string_lossy().into_owned();
    let leaf_s = leaf_dir.join("leaf.blend").to_string_lossy().into_owned();
    let load_json = serde_json::json!({
        "path": leaf_s,
        "link": true,
        "override": true,
        "relative": true,
        "datablocks": {"objects": ["LeafMesh"]},
    })
    .to_string();
    let open_json = serde_json::json!({"path": master_s}).to_string();
    let save_json = serde_json::json!({"path": master_s}).to_string();
    for args in [
        vec![
            "--session",
            "seed",
            "--daemon",
            "session.open",
            "--json",
            open_json.as_str(),
        ],
        vec![
            "--session",
            "seed",
            "--daemon",
            "asset.load",
            "--json",
            load_json.as_str(),
        ],
        vec![
            "--session",
            "seed",
            "--daemon",
            "session.save",
            "--json",
            save_json.as_str(),
        ],
    ] {
        let out = run_ba_env(&seed_root, None, &assets_dir, &args, None);
        assert!(
            out.status.success(),
            "seed step {args:?} failed: {} {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let _ = run_ba_env(
        &seed_root,
        None,
        &assets_dir,
        &["--session", "seed", "--no-start", "session.shutdown"],
        None,
    );
    let master_bytes = std::fs::read(&master).unwrap();
    let blend = ba_blend::Blend::parse(&master_bytes).expect("master parses");
    assert!(
        blend.external_files().any(|e| e.path == "//sub/leaf.blend"),
        "master.blend must store a portable //sub/leaf.blend link, got {:?}",
        blend.external_files().map(|e| e.path).collect::<Vec<_>>()
    );
    studio.join("shots/s01/main.blood")
}

fn compile_extension(root: &Path, ext_dir: &Path) -> PathBuf {
    write(&ext_dir.join("extension.toml"), extension_toml().as_bytes());
    write(
        &ext_dir.join("package.blood"),
        br#"Package {
    name: "baku_pure_ext"
    version: "1.0.0"
    ffi: Ffi { symbols: ["@indirect", "ba_ext_init_blood", "baku_pure_ext_marker"] }
}
"#,
    );
    write(
        &ext_dir.join("src/lib.blood"),
        extension_source().as_bytes(),
    );
    write(
        &ext_dir.join("blood/package.blood"),
        br#"Package {
    name: "baku_pure_ext"
    version: "1.0.0"
}
"#,
    );
    write(
        &ext_dir.join("blood/src/lib.blood"),
        br#"namespace baku_pure_ext

pub fn marker_len() -> u32 {
    11u32
}
"#,
    );
    write(&ext_dir.join("assets/marker.bin"), b"PURE_EXT_ASSET");

    let blood = real_blood().expect("blood compiler");
    let host = ba_ext::native_v2::host_target_triple();
    let lib_name = format!(
        "{}baku_pure_ext.{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_EXTENSION
    );
    let lib_path = ext_dir.join("lib").join(&host).join(&lib_name);
    std::fs::create_dir_all(lib_path.parent().unwrap()).unwrap();
    let cache = root.join("ext-blood-cache");
    std::fs::create_dir_all(&cache).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&cache, std::fs::Permissions::from_mode(0o700)).unwrap();
    }
    let out = Command::new(&blood)
        .args([
            "--no-color",
            "build",
            "baku_pure_ext",
            "--release",
            "--emit",
            "cdylib",
            "-o",
        ])
        .arg(&lib_path)
        .current_dir(ext_dir)
        .env("BLOOD_TOOLCHAIN", "local")
        .env("BLOOD_CACHE_DIR", &cache)
        .output()
        .expect("spawn blood build extension");
    assert!(
        out.status.success(),
        "blood build extension failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        lib_path.is_file(),
        "missing compiled extension {}",
        lib_path.display()
    );
    lib_path
}

#[test]
fn remote_run_child_linked_assets_and_pure_blood_abi_v3_ext() {
    if real_blood().is_none() {
        eprintln!(
            "skipping remote_run_child_linked_assets_and_pure_blood_abi_v3_ext: blood compiler not found"
        );
        return;
    }
    let root = common::root("rr-linked");
    let studio = root.join("studio");
    std::fs::create_dir_all(&studio).unwrap();
    let main_blood = seed_linked_project(&root, &studio);
    write(
        &main_blood,
        r##"use baku;
use baku_pure_ext;

pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt, std.sys.Stdio } fails { baku.BaError } {
    let _ = s.link_asset("assets/master.blend", "Hero", true)?
    let _ = s.link_asset("assets/master.blend", "LeafMesh", true)?
    std.sys.Stdio.write_out(std.bytes.of_str("LINKED_OK\n")) ?? ()
    let n = baku_pure_ext.marker_len()
    std.sys.Stdio.write_out(std.bytes.of_str("EXT_LEN=${n}\n")) ?? ()
    let req: Vec<u8> = Vec.new<u8>()
    let marker = s.ext_call("baku.pure_ext.marker", req.view_of())?
    let name = std.text.from_utf8_lossy(marker.view_of())
    std.sys.Stdio.write_out(std.bytes.of_str("EXT_MARKER=${name}\n")) ?? ()
    let _ = s.box(name, 0.25, 0.25, 0.25)?.at(0.0, 0.0, 1.0)?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "Main",
        camera: baku.camera(35.0).at(0.0, -3.0, 1.0).look_at(0.0, 0.0, 0.5),
    })?
}
"##,
    );

    let ext_dir = studio.join(".baku/extensions/baku_pure_ext");
    compile_extension(&root, &ext_dir);

    let bundle = root.join("linked.brrb");
    let packed = pack_input_bundle(PackInput {
        script: main_blood.to_str().unwrap(),
        inline_code: None,
        work_cwd: &studio,
        asset_root: Some(&studio),
        inputs: &[],
        spec: RemoteRunSpec {
            session_id: "linked-ext".into(),
            keep_session: false,
            reset: true,
            frames: vec![0],
            width: Some(160),
            height: Some(120),
            samples: Some(4),
            engine: Some("CYCLES".into()),
            ..Default::default()
        },
        out_path: &bundle,
    })
    .expect("pack linked+extension bundle");
    for expected in [
        "shots/s01/main.blood",
        "assets/master.blend",
        "assets/sub/leaf.blend",
    ] {
        assert!(
            packed.files.iter().any(|f| f == expected),
            "input bundle missed {expected}: {:?}",
            packed.files
        );
    }
    assert!(
        packed
            .spec
            .extensions
            .required
            .iter()
            .any(|r| r.id == "baku.pure_ext"),
        "extension requirement not discovered automatically: {:?}",
        packed.spec.extensions.required
    );
    assert!(
        packed
            .spec
            .extensions
            .sources
            .iter()
            .any(|s| s.id == "baku.pure_ext" && Path::new(&s.source).ends_with("baku_pure_ext")),
        "extension source not attached automatically: {:?}",
        packed.spec.extensions.sources
    );

    let workspace = root.join("child-ws");
    let runtime = root.join("child-rt");
    let child_home = root.join("child-home");
    let child_cache = root.join("child-cache");
    std::fs::create_dir_all(&child_home).unwrap();
    std::fs::create_dir_all(&child_cache).unwrap();
    let ext_parent = studio.join(".baku/extensions");
    let mut child = ChildWrap::spawn(
        &workspace,
        &runtime,
        "linked-ext",
        &[
            ("HOME", child_home.as_path()),
            ("XDG_CACHE_HOME", child_cache.as_path()),
            ("BA_EXTENSIONS_DIR", ext_parent.as_path()),
        ],
    );
    let out = root.join("linked.scene");
    let (_, resp) = child.run(&bundle, &out);
    let stderr_path = child.stderr_path.clone();
    let (meta, stdout) = wait_done(resp, || {
        std::fs::read_to_string(&stderr_path).unwrap_or_default()
    });
    assert!(stdout.contains("LINKED_OK"), "stdout {stdout:?}");
    assert!(stdout.contains("EXT_LEN=11"), "stdout {stdout:?}");
    assert!(
        stdout.contains("EXT_MARKER=ExtBloodBox"),
        "stdout {stdout:?}"
    );
    let sealed = std::fs::read(&out).expect("sealed linked scene");
    assert!(sealed.starts_with(b"BLENDER") || sealed.starts_with(&[0x28, 0xb5, 0x2f, 0xfd]));
    assert_eq!(meta.raw_scene_len as usize, sealed.len());
    assert_eq!(meta.raw_scene_sha256, sha256(&sealed));
    let index = ba_protocol::farm::linked::Index::parse(&sealed)
        .expect("valid BALINK01 index")
        .expect("linked index present");
    let mut slots: Vec<String> = index.files.iter().map(|(s, _)| s.clone()).collect();
    slots.sort();
    eprintln!("[test2] linked slots={slots:?} scene={}", index.scene);
    assert!(
        slots.iter().any(|s| s.ends_with("master.blend")),
        "missing master.blend slot: {slots:?}"
    );
    assert!(
        slots.iter().any(|s| s.ends_with("leaf.blend")),
        "missing leaf.blend slot: {slots:?}"
    );

    let scene = &sealed[..index.scene_len];
    assert!(scene.starts_with(b"BLENDER") || scene.starts_with(&[0x28, 0xb5, 0x2f, 0xfd]));
    let names = blend_object_names(scene);
    eprintln!("[test2] sealed objects={names:?}");
    assert!(
        names.iter().any(|n| n == "Hero"),
        "linked Hero missing: {names:?}"
    );
    assert!(
        names.iter().any(|n| n == "LeafMesh"),
        "nested linked LeafMesh missing: {names:?}"
    );
    assert!(
        names.iter().any(|n| n == "ExtBloodBox"),
        "extension output object missing: {names:?}"
    );

    // Verify embedded linked .blend payloads parse and match their sources.
    let files_len: usize = index.files.iter().map(|(_, len)| *len).sum();
    let mut rest = &sealed[index.scene_len..index.scene_len + files_len];
    for (slot, len) in &index.files {
        let (file, tail) = rest.split_at(*len);
        rest = tail;
        let blend = ba_blend::Blend::parse(file)
            .unwrap_or_else(|e| panic!("linked slot {slot} is not a valid .blend: {e}"));
        let obj_names: Vec<String> = blend.ids("OB").map(|o| o.id_name().to_owned()).collect();
        if slot.ends_with("leaf.blend") {
            assert!(
                obj_names.iter().any(|n| n == "LeafMesh"),
                "leaf slot {slot} names {obj_names:?}"
            );
        } else if slot.ends_with("master.blend") {
            assert!(
                obj_names.iter().any(|n| n == "Hero"),
                "master slot {slot} names {obj_names:?}"
            );
        }
    }
    assert!(rest.is_empty(), "unindexed linked payload bytes");
    assert!(
        sealed[index.scene_len + files_len..].ends_with(ba_protocol::farm::linked::MAGIC),
        "missing BALINK01 footer after linked payloads"
    );
    child.shutdown();
    let _ = std::fs::remove_dir_all(&root);
}
struct Node {
    root: PathBuf,
    blood: String,
}

impl Node {
    fn new(root: &Path, blood: &str) -> Self {
        for sub in [
            "cfg/baku", "home", "rt", "state", "cache", "tmp", "roaming", "locks",
        ] {
            std::fs::create_dir_all(root.join(sub)).unwrap();
        }
        write(
            &root.join("cfg/baku/config.json"),
            br#"{"farm":true,"tasks":true,"gpu":false}"#,
        );
        write(
            &root.join("cfg/baku/farm-policy.json"),
            br#"{"loopback":true,"relay":false,"mdns":false,"device":"CPU"}"#,
        );
        Self {
            root: root.to_path_buf(),
            blood: blood.to_owned(),
        }
    }

    fn apply_env(&self, cmd: &mut Command) {
        let root = &self.root;
        cmd.env_clear();
        for key in [
            "PATH",
            "LD_LIBRARY_PATH",
            "DYLD_LIBRARY_PATH",
            "SystemRoot",
            "WINDIR",
        ] {
            if let Some(v) = std::env::var_os(key) {
                cmd.env(key, v);
            }
        }
        for (key, sub) in [
            ("HOME", "home"),
            ("USERPROFILE", "home"),
            ("XDG_CONFIG_HOME", "cfg"),
            ("APPDATA", "roaming"),
            ("XDG_CACHE_HOME", "cache"),
            ("LOCALAPPDATA", "cache"),
            ("TEMP", "tmp"),
            ("TMP", "tmp"),
            ("TMPDIR", "tmp"),
            ("BAKU_STATE_DIR", "state"),
            ("BAKU_RUNTIME_DIR", "rt"),
            ("BAKU_GPU_SLOT_PREFIX", "locks/gpu"),
        ] {
            cmd.env(key, root.join(sub));
        }
        cmd.env("BAKU_CONFIG", root.join("cfg/baku/config.json"))
            .env("BAKU_DAEMON_BIN", daemon_bin())
            .env("BAKU_TASKS", "false")
            .env("BAKU_GPU", "0")
            .env("BAKU_CYCLES_DEVICE", "CPU")
            .env("CUDA_VISIBLE_DEVICES", "")
            .env("HIP_VISIBLE_DEVICES", "")
            .env("ROCR_VISIBLE_DEVICES", "")
            .env("BLOOD", &self.blood);
        if let Ok(worker) = std::env::var("BA_CYCLES_WORKER") {
            cmd.env("BA_CYCLES_WORKER", worker);
        }
    }

    fn ba_command(&self) -> Command {
        let mut cmd = Command::new(ba_bin());
        self.apply_env(&mut cmd);
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        cmd
    }

    fn ba(&self, args: &[&str], cwd: &Path, stdin_data: Option<&str>) -> std::process::Output {
        let mut cmd = self.ba_command();
        cmd.args(args).current_dir(cwd);
        if let Some(data) = stdin_data {
            cmd.stdin(Stdio::piped());
            let mut child = cmd.spawn().expect("spawn ba");
            child
                .stdin
                .take()
                .unwrap()
                .write_all(data.as_bytes())
                .unwrap();
            child.wait_with_output().expect("wait ba")
        } else {
            cmd.output().expect("run ba")
        }
    }

    fn admin(&self, args: &[&str]) -> std::process::Output {
        let mut cmd = Command::new(daemon_bin());
        self.apply_env(&mut cmd);
        cmd.args(["--farm-admin"]).args(args);
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        cmd.output().expect("run farm admin")
    }

    fn spawn_worker(&self, token: &str) -> (Child, PathBuf) {
        let mut cmd = self.ba_command();
        let log_path = self.root.join("worker.log");
        let log = std::fs::File::create(&log_path).unwrap();
        cmd.args(["worker", "join", "--token", "--ephemeral"])
            .env("BAKU_JOIN_TOKEN", token)
            .stdin(Stdio::null())
            .stdout(Stdio::from(log.try_clone().unwrap()))
            .stderr(Stdio::from(log));
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }
        let child = cmd.spawn().expect("spawn cloud worker");
        (child, log_path)
    }
}

struct WorkerProc {
    child: Child,
    log: PathBuf,
}

impl WorkerProc {
    fn kill(&mut self) {
        #[cfg(unix)]
        if let Ok(pid) = i32::try_from(self.child.id()) {
            // SAFETY: the child is the leader of its own fresh process group.
            unsafe {
                libc::killpg(pid, libc::SIGKILL);
            }
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }

    fn log_text(&self) -> String {
        std::fs::read_to_string(&self.log).unwrap_or_default()
    }
}

impl Drop for WorkerProc {
    fn drop(&mut self) {
        if matches!(self.child.try_wait(), Ok(None)) {
            self.kill();
        }
    }
}

struct CloudGuard {
    home: Node,
    invites: Vec<String>,
    workers: Vec<WorkerProc>,
    root: PathBuf,
}

impl CloudGuard {
    /// Join `workers` cloud workers to `home` through single-use invites and wait
    /// until every one of them advertises idle.
    fn start(root: &Path, home: Node, blood: &Path, session: &str, workers: usize) -> Self {
        let mut guard = Self {
            home,
            invites: Vec::new(),
            workers: Vec::new(),
            root: root.to_path_buf(),
        };
        let blood = blood.to_string_lossy();
        for i in 0..workers {
            // Invite requires a private stdout pipe; Command::output gives a pipe.
            let mut invite_cmd = guard.home.ba_command();
            invite_cmd.args(["--session", session, "worker", "invite"]);
            let inv = invite_cmd.output().expect("invite worker");
            assert!(
                inv.status.success(),
                "invite {i} failed: stdout={} stderr={}",
                String::from_utf8_lossy(&inv.stdout),
                String::from_utf8_lossy(&inv.stderr)
            );
            let stderr = String::from_utf8_lossy(&inv.stderr);
            let id = stderr
                .split_whitespace()
                .skip_while(|w| *w != "invite")
                .nth(1)
                .unwrap_or_else(|| panic!("missing invite id in stderr: {stderr:?}"))
                .to_owned();
            assert_eq!(id.len(), 32, "bad invite id {id:?}");
            let token = String::from_utf8(inv.stdout).unwrap().trim().to_owned();
            assert!(token.starts_with("bkt1_"), "bad worker ticket");
            guard.invites.push(id);
            let worker_node = Node::new(&root.join(format!("nodes/w{i}")), &blood);
            let (child, log) = worker_node.spawn_worker(&token);
            guard.workers.push(WorkerProc { child, log });
        }

        let deadline = Instant::now() + Duration::from_secs(90);
        let mut ready = vec![false; workers];
        while ready.iter().any(|r| !r) {
            for (i, id) in guard.invites.iter().enumerate() {
                if ready[i] {
                    continue;
                }
                let out = guard.home.admin(&["inspect", id]);
                if String::from_utf8_lossy(&out.stdout).trim() == "idle" {
                    ready[i] = true;
                }
            }
            if ready.iter().all(|r| *r) {
                break;
            }
            if Instant::now() >= deadline {
                for (i, w) in guard.workers.iter().enumerate() {
                    eprintln!("worker {i} log:\n{}", w.log_text());
                }
                panic!("cloud workers did not become idle; ready={ready:?}");
            }
            std::thread::sleep(Duration::from_millis(250));
        }
        guard
    }
}

impl Drop for CloudGuard {
    fn drop(&mut self) {
        let root = &self.root;
        let _ = self.home.ba(
            &["--session", "s1", "--no-start", "session.shutdown"],
            root,
            None,
        );
        for id in &self.invites {
            let _ = self.home.admin(&["revoke", id]);
        }
        for worker in &mut self.workers {
            worker.kill();
        }
        #[cfg(target_os = "linux")]
        {
            let needle = root.to_string_lossy().into_owned().into_bytes();
            for p in std::fs::read_dir("/proc")
                .into_iter()
                .flatten()
                .flatten()
                .filter_map(|e| e.file_name().to_str().and_then(|s| s.parse::<i32>().ok()))
            {
                let Ok(env) = std::fs::read(format!("/proc/{p}/environ")) else {
                    continue;
                };
                if env.split(|b| *b == 0).any(|part| {
                    part.starts_with(b"BAKU_RUNTIME_DIR=")
                        && part.windows(needle.len()).any(|w| w == needle.as_slice())
                }) {
                    // SAFETY: best-effort cleanup of daemons spawned in this test's private runtime root.
                    unsafe {
                        libc::kill(p, libc::SIGKILL);
                    }
                }
            }
        }
        let _ = std::fs::remove_dir_all(root);
    }
}

fn parse_json(out: &std::process::Output, what: &str) -> Value {
    assert!(
        out.status.success(),
        "{what} failed ({:?}): stdout={} stderr={}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
        panic!(
            "{what} produced invalid JSON ({e}): stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        )
    })
}

#[test]
fn three_pod_cli_cloud_only_two_step_warm_edit_and_pull_scene() {
    if !cycles_worker_ready() {
        eprintln!(
            "skipping three_pod_cli_cloud_only_two_step_warm_edit_and_pull_scene: BA_CYCLES_WORKER not configured"
        );
        return;
    }
    let Some(blood) = real_blood() else {
        eprintln!(
            "skipping three_pod_cli_cloud_only_two_step_warm_edit_and_pull_scene: blood compiler not found"
        );
        return;
    };
    let root = common::root("rr-cloud3");
    let studio = root.join("studio");
    std::fs::create_dir_all(&studio).unwrap();
    write(
        &studio.join("scene.blood"),
        r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.fps(24u32)?
    s.frame_range(1i32, 3i32)?
    s.sky(0.01, 0.01, 0.02)?
    let dark = s.material("DarkFloor", baku.pbr(0.01, 0.01, 0.01, 0.0, 0.95))?
    let _ = s.box("Floor", 4.0, 4.0, 0.1)?.at(0.0, 0.0, -0.05)?.mat(dark)?
    let _ = s.light(baku.area(250.0, 1.5).at(0.0, -1.2, 2.2).look_at(0.0, 0.0, 0.35))?
    let _ = s.snow(baku.Snow {
        materials: [baku.snow_powder()],
        cell: 0.06,
        min: [-0.3, -0.2, -0.02],
        max: [0.3, 0.2, 0.35],
        last_frame: 3u32,
        solids: [baku.SnowSolid.plane_z(0.0).with_grip(0.6, 200.0)],
        volumes: [baku.SnowVolume.ball([-0.16, 0.0, 0.22], 0.1).velocity([3.2, 0.0, -2.5]).rest(false)],
        couple_liquid: false,
    })?
    s.shot(baku.Shot {
        frame: 0,
        name: "Main",
        camera: baku.camera(35.0).at(0.0, -2.0, 0.55).look_at(0.0, 0.0, 0.35),
    })?
}
"#,
    );

    let home = Node::new(&root.join("nodes/home"), "/nonexistent/blood");
    let guard = CloudGuard::start(&root, home, &blood, "s1", 3);
    let ids = guard.invites.join(",");
    eprintln!("[test3] invites={ids}");

    // Step 1: two-step build+bake; Home has no Blood compiler, proving Home never compiles/runs it.
    let run1_out = guard.home.ba(
        &[
            "--session",
            "s1",
            "run",
            "scene.blood",
            "--invite",
            &ids,
            "--cloud-only",
            "--frame_start",
            "1",
            "--frame_end",
            "3",
            "--width",
            "160",
            "--height",
            "120",
            "--samples",
            "4",
        ],
        &studio,
        None,
    );
    let run1 = parse_json(&run1_out, "step1 cloud run");
    eprintln!("[test3] step1 run: {run1}");
    assert_eq!(run1["ok"], true);
    assert_eq!(run1["remote"], true);
    assert_eq!(run1["home_bake_bytes_sent"], 0);
    assert_eq!(run1["home_bake_bytes_recv"], 0);
    assert!(run1["logical_bytes"].as_u64().unwrap() > 0);
    assert_eq!(
        run1["has_sim_bundle"], true,
        "snow must bake into BASIM001: {run1}"
    );
    assert!(run1["sim_bytes"].as_u64().unwrap() > 0);
    let cas_new_1 = run1["cas_new_bytes"].as_u64().unwrap();
    let cas_reused_1 = run1["cas_reused_bytes"].as_u64().unwrap();
    let logical_1 = run1["logical_bytes"].as_u64().unwrap();
    let input_uploaded_1 = run1["input_bytes_uploaded"].as_u64().unwrap();
    let input_bundle_1 = run1["input_bundle_bytes"].as_u64().unwrap();
    eprintln!(
        "[test3] byte accounting step1: home_bake_bytes_sent={} home_bake_bytes_recv={} remote_run_input_bytes_sent(input_bytes_uploaded)={} input_bundle_bytes={} cas_new_bytes={} cas_reused_bytes={} logical_bytes={} sim_bytes={}",
        run1["home_bake_bytes_sent"],
        run1["home_bake_bytes_recv"],
        input_uploaded_1,
        input_bundle_1,
        cas_new_1,
        cas_reused_1,
        logical_1,
        run1["sim_bytes"]
    );

    // Step 2: parallel render sequence across the three pods (adaptive chunking).
    let out_dir = root.join("frames");
    let out_dir_s = out_dir.to_string_lossy().into_owned();
    let seq_out = guard.home.ba(
        &[
            "--session",
            "s1",
            "render.sequence",
            "--invite",
            &ids,
            "--cloud-only",
            "--frame_start",
            "1",
            "--frame_end",
            "3",

            "--out_dir",
            &out_dir_s,
        ],
        &studio,
        None,
    );
    let seq = parse_json(&seq_out, "step2 render.sequence");
    eprintln!("[test3] step2 render.sequence: {seq}");
    assert_eq!(seq["frames_rendered"], 3);
    for frame in 1..=3 {
        let p = out_dir.join(format!("frame_{frame:04}.png"));
        assert!(p.is_file(), "missing rendered frame {}", p.display());
        let (luma, dims) = mean_luma(&p);
        eprintln!("[test3] frame {frame}: dims={dims:?} luma={luma:.3}");
        assert_eq!(dims, (160, 120), "unexpected frame size for {frame}");
        assert!(luma > 0.5, "frame {frame} is black: luma={luma}");
    }

    let status_deadline = Instant::now() + Duration::from_secs(5);
    let mut found_remote_job = false;
    let mut max_peer_bytes = 0u64;
    let last_jobs = loop {
        let status_out = guard.home.ba(&["status"], &root, None);
        let status = parse_json(&status_out, "home status");
        let jobs = status["farm"]["jobs"]
            .as_array()
            .unwrap_or_else(|| panic!("missing farm jobs in status: {status}"));
        for job in jobs {
            if job["stage"] != "complete" {
                continue;
            }
            let hit = job["home_scene_bytes_sent"] == 0
                && job["peer_bytes_transferred"].as_u64().unwrap_or(0) > 0;
            max_peer_bytes =
                max_peer_bytes.max(job["peer_bytes_transferred"].as_u64().unwrap_or(0));
            if hit {
                found_remote_job = true;
            }
        }
        if found_remote_job || Instant::now() >= status_deadline {
            eprintln!("[test3] status farm: {}", status["farm"]);
            break jobs.clone();
        }
        std::thread::sleep(Duration::from_millis(100));
    };
    assert!(
        found_remote_job,
        "no complete render job with home_scene_bytes_sent==0 and peer_bytes_transferred>0: {last_jobs:?}"
    );
    eprintln!(
        "[test3] byte accounting status: home_scene_bytes_sent=0 peer_bytes_transferred(pod_to_pod_bytes)={max_peer_bytes}"
    );

    // Step 3: warm incremental edit on the pinned seeder + pull the baked scene + render.frame.
    let warm_code = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    std.sys.Stdio.write_out(std.bytes.of_str("CLOUD_WARM_EDIT\n")) ?? ()
    let floor = s.object("Floor")?
    let _ = floor.at(0.0, 0.0, -0.30)?
}
"#;
    let baked = root.join("baked.blend");
    let baked_s = baked.to_string_lossy().into_owned();
    let warm_out = guard.home.ba(
        &[
            "run",
            "-",
            "--session",
            "s1",
            "--invite",
            &ids,
            "--cloud-only",
            "--pull-scene",
            &baked_s,
        ],
        &studio,
        Some(warm_code),
    );
    let warm = parse_json(&warm_out, "step3 warm edit + pull-scene");
    eprintln!("[test3] step3 warm run: {warm}");
    assert_eq!(warm["ok"], true);
    assert_eq!(warm["remote"], true);
    assert_eq!(warm["home_bake_bytes_sent"], 0);
    assert!(
        warm["cas_reused_bytes"].as_u64().unwrap() > 0,
        "warm edit must reuse producer CAS bytes: {warm}"
    );
    assert!(
        warm["stdout"]
            .as_str()
            .unwrap_or("")
            .contains("CLOUD_WARM_EDIT")
    );
    assert!(baked.is_file(), "pulled baked.blend missing");
    let baked_bytes = std::fs::read(&baked).unwrap();
    assert!(baked_bytes.starts_with(b"BLENDER") || baked_bytes.starts_with(&[0x28, 0xb5, 0x2f, 0xfd]));
    let base = base_blend_bytes(&baked_bytes);
    let names = blend_object_names(base);
    assert!(
        names.iter().any(|n| n == "Floor"),
        "pulled baked scene lost Floor: {names:?}"
    );
    eprintln!(
        "[test3] byte accounting step3: home_bake_bytes_sent={} home_bake_bytes_recv={} remote_run_input_bytes_sent(input_bytes_uploaded)={} cas_new_bytes={} cas_reused_bytes={} logical_bytes={}",
        warm["home_bake_bytes_sent"],
        warm["home_bake_bytes_recv"],
        warm["input_bytes_uploaded"],
        warm["cas_new_bytes"],
        warm["cas_reused_bytes"],
        warm["logical_bytes"]
    );

    let still = root.join("frame1.png");
    let still_s = still.to_string_lossy().into_owned();
    let still_out = guard.home.ba(
        &[
            "--session",
            "s1",
            "render.frame",
            "--invite",
            &ids,
            "--cloud-only",
            "--frame",
            "1",
            "--path",
            &still_s,
        ],
        &studio,
        None,
    );
    let still_json = parse_json(&still_out, "step3 render.frame");
    eprintln!("[test3] step3 render.frame: {still_json}");
    assert!(still.is_file(), "render.frame output missing");
    let (luma, dims) = mean_luma(&still);
    eprintln!("[test3] render.frame: dims={dims:?} luma={luma:.3}");
    assert!(dims.0 > 0 && dims.1 > 0);
    assert!(luma > 0.5, "render.frame output is black: luma={luma}");

    // Step 4: fail closed without cloud capacity or with a bogus invite.
    let no_provider = guard
        .home
        .ba(&["run", "scene.blood", "--cloud-only"], &studio, None);
    assert!(
        !no_provider.status.success(),
        "cloud-only run without provider/invite must fail"
    );
    let no_provider_text = format!(
        "{}{}",
        String::from_utf8_lossy(&no_provider.stdout),
        String::from_utf8_lossy(&no_provider.stderr)
    );
    assert!(
        no_provider_text.contains("--cloud-only")
            && (no_provider_text.contains("--provider") || no_provider_text.contains("--invite")),
        "unhelpful no-provider diagnostic: {no_provider_text}"
    );

    let bogus = guard.home.ba(
        &[
            "run",
            "scene.blood",
            "--session",
            "s1",
            "--invite",
            "00000000000000000000000000000000",
            "--cloud-only",
        ],
        &studio,
        None,
    );
    assert!(!bogus.status.success(), "bogus invite run must fail closed");
    let bogus_text = format!(
        "{}{}",
        String::from_utf8_lossy(&bogus.stdout),
        String::from_utf8_lossy(&bogus.stderr)
    );
    assert!(
        !bogus_text.trim().is_empty(),
        "bogus invite produced no diagnostic"
    );
    assert!(
        bogus_text.to_ascii_lowercase().contains("worker")
            || bogus_text.to_ascii_lowercase().contains("invite")
            || bogus_text.to_ascii_lowercase().contains("cloud"),
        "unhelpful bogus-invite diagnostic: {bogus_text}"
    );
    eprintln!(
        "[test3] fail-closed diagnostics:\n  no-provider: {no_provider_text}\n  bogus-invite: {bogus_text}"
    );
}

#[test]
fn multi_mb_ext_source_cloud_only_remote_run_and_p2p_render() {
    if !cycles_worker_ready() {
        eprintln!(
            "skipping multi_mb_ext_source_cloud_only_remote_run_and_p2p_render: BA_CYCLES_WORKER not configured"
        );
        return;
    }
    let Some(blood) = real_blood() else {
        eprintln!(
            "skipping multi_mb_ext_source_cloud_only_remote_run_and_p2p_render: blood compiler not found"
        );
        return;
    };
    let root = common::root("rr-ext-mb");
    let studio = root.join("studio");
    std::fs::create_dir_all(&studio).unwrap();

    // Build a multi-MB (20 MiB incompressible, multi-chunk / multi-batch) extension bundle.
    let ext_dir = root.join("external_ext/baku_pure_ext");
    compile_extension(&root, &ext_dir);
    let weights_len = 20 * 1024 * 1024usize;
    let mut weights = vec![0u8; weights_len];
    let mut st = 0x517C_C1B7_2722_0A95u64;
    let (chunks, _) = weights.as_chunks_mut::<8>();
    for chunk in chunks {
        st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = st;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        *chunk = z.to_le_bytes();
    }
    write(&ext_dir.join("assets/weights.bin"), &weights);

    write(
        &studio.join("scene.blood"),
        r##"use baku;
use baku_pure_ext;

pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt, std.sys.Stdio } fails { baku.BaError } {
    s.fps(24u32)?
    s.frame_range(1i32, 2i32)?
    s.sky(0.05, 0.06, 0.09)?
    let req: Vec<u8> = Vec.new<u8>()
    let marker = s.ext_call("baku.pure_ext.marker", req.view_of())?
    let name = std.text.from_utf8_lossy(marker.view_of())
    std.sys.Stdio.write_out(std.bytes.of_str("EXT_MARKER=${name}\n")) ?? ()
    let mat = s.material("HeroMat", baku.pbr(0.8, 0.4, 0.2, 0.0, 0.4))?
    let _ = s.box(name, 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.5)?.mat(mat)?
    let _ = s.light(baku.area(250.0, 1.5).at(0.0, -2.0, 2.5).look_at(0.0, 0.0, 0.5))?
    s.shot(baku.Shot {
        frame: 0,
        name: "Main",
        camera: baku.camera(35.0).at(0.0, -3.2, 1.0).look_at(0.0, 0.0, 0.5),
    })?
}
"##,
    );

    let home = Node::new(&root.join("nodes/home"), "/nonexistent/blood");
    let guard = CloudGuard::start(&root, home, &blood, "s-ext", 2);
    let ids = guard.invites.join(",");

    let ext_flag = format!("baku.pure_ext={}", ext_dir.display());
    let run_out = guard.home.ba(
        &[
            "--session",
            "s-ext",
            "run",
            "scene.blood",
            "--invite",
            &ids,
            "--cloud-only",
            "--ext-source",
            &ext_flag,
            "--frame_start",
            "1",
            "--frame_end",
            "2",
            "--width",
            "160",
            "--height",
            "120",
            "--samples",
            "4",
        ],
        &studio,
        None,
    );
    let run_json = parse_json(&run_out, "multi-MB ext cloud-only run");
    eprintln!("[ext-mb] run: {run_json}");
    assert_eq!(run_json["ok"], true);
    assert_eq!(run_json["remote"], true);
    assert_eq!(run_json["home_bake_bytes_sent"], 0);
    assert_eq!(run_json["home_bake_bytes_recv"], 0);
    assert_eq!(run_json["stdout"], "EXT_MARKER=ExtBloodBox\n");
    assert!(
        run_json["logical_bytes"].as_u64().unwrap_or(0)
            > run_json["raw_scene_bytes"].as_u64().unwrap_or(0) + weights_len as u64,
        "expected pinned logical_bytes to include BAEXTE01 multi-MB extension envelope: {run_json}"
    );
    assert!(
        run_json["input_bytes_uploaded"].as_u64().unwrap_or(0) >= weights_len as u64,
        "expected >=20 MiB extension upload: {run_json}"
    );

    let out_dir = root.join("frames");
    let out_dir_s = out_dir.to_string_lossy().into_owned();
    let seq_out = guard.home.ba(
        &[
            "--session",
            "s-ext",
            "render.sequence",
            "--invite",
            &ids,
            "--cloud-only",
            "--frame_start",
            "1",
            "--frame_end",
            "2",
            "--out_dir",
            &out_dir_s,
        ],
        &studio,
        None,
    );
    let seq_json = parse_json(&seq_out, "multi-MB ext cloud-only render.sequence");
    eprintln!("[ext-mb] render.sequence: {seq_json}");
    assert_eq!(seq_json["frames_rendered"], 2);
    for frame in 1..=2 {
        let p = out_dir.join(format!("frame_{frame:04}.png"));
        assert!(p.is_file(), "missing rendered frame {}", p.display());
        let (luma, dims) = mean_luma(&p);
        assert_eq!(dims, (160, 120));
        assert!(luma > 0.5, "frame {frame} is black: luma={luma}");
    }

    let status_out = guard.home.ba(&["status"], &root, None);
    let status = parse_json(&status_out, "home status after multi-MB ext render");
    let jobs = status["farm"]["jobs"].as_array().expect("farm jobs array");
    let job = jobs
        .iter()
        .find(|j| j["session"].as_str() == Some("s-ext") && j["verified"].as_u64() == Some(2))
        .expect("render job in status");
    assert_eq!(job["home_scene_bytes_sent"], 0, "{job}");
    assert!(
        job["peer_bytes_transferred"].as_u64().unwrap_or(0) > 0,
        "expected pod-to-pod transfer for multi-MB ext scene: {job}"
    );
}

/// Share of pixels that clearly differ between two renders of one size.
fn changed_share(a: &Path, b: &Path) -> f64 {
    let open = |path: &Path| {
        image::open(path)
            .unwrap_or_else(|e| panic!("open {}: {e}", path.display()))
            .to_rgb8()
    };
    let (a, b) = (open(a), open(b));
    assert_eq!(a.dimensions(), b.dimensions());
    let changed = a
        .pixels()
        .zip(b.pixels())
        .filter(|(a, b)| a.0.iter().zip(b.0).any(|(a, b)| a.abs_diff(b) > 40))
        .count();
    changed as f64 / a.pixels().len() as f64
}

/// Render frames 2 and 9 of a pure-Blood jet on a cloud worker, with the script
/// and its simulation run there (`ba run --cloud-only`) or in a local session,
/// which renders them itself as well.
fn blood_jet_on_cloud_worker(tag: &str, solve_on_worker: bool) {
    if !cycles_worker_ready() {
        eprintln!("skipping {tag}: BA_CYCLES_WORKER not configured");
        return;
    }
    let Some(blood) = real_blood() else {
        eprintln!("skipping {tag}: blood compiler not found");
        return;
    };
    let root = common::root(tag);
    let studio = root.join("studio");
    // Two jets, the second one long after the first; only the liquid ever moves.
    write(
        &studio.join("scene.blood"),
        r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.fps(24u32)?
    s.frame_range(0i32, 9i32)?
    s.sky(0.6, 0.6, 0.65)?
    let pale = s.material("Pale", baku.pbr(0.8, 0.8, 0.8, 0.0, 0.9))?
    let _ = s.box("Floor", 4.0, 4.0, 0.1)?.at(0.0, 0.0, -0.05)?.mat(pale)?
    let _ = s.light(baku.area(120.0, 1.5).at(0.0, -1.2, 2.2).look_at(0.0, 0.0, 0.2))?
    s.blood_jet(baku.Fluid {
        min: [-0.5, -0.3, -0.05], max: [0.5, 0.3, 0.6], grid: [48, 28, 32],
        emitters: [
            baku.FluidEmitter.jet([-0.25, 0.0, 0.5], [0.0, 0.0, -2.0], 0.06, 0u32, 3u32),
            baku.FluidEmitter.jet([0.25, 0.0, 0.5], [0.0, 0.0, -2.0], 0.06, 5u32, 9u32),
        ],
        colliders: [baku.FluidCollider.box([0.0, 0.0, -0.03], [0.5, 0.3, 0.03], true)],
    }.air_shear(90.0, 1.8, 0.26).with_splash(baku.FluidSplash { velocity_threshold: 1.6, crest_threshold: 0.10, radius_min: 0.0012, radius_max: 0.0038, lifetime: 0.8, air_drag: 0.3 }))?
    s.shot(baku.Shot {
        frame: 0,
        name: "Main",
        camera: baku.camera(35.0).at(0.0, -1.6, 0.5).look_at(0.0, 0.0, 0.2),
    })?
}
"#,
    );

    let home = Node::new(&root.join("nodes/home"), &blood.to_string_lossy());
    let guard = CloudGuard::start(&root, home, &blood, "s1", 1);
    let ids = guard.invites.join(",");
    let cloud = ["--session", "s1", "--invite", &ids, "--cloud-only"];
    let size = ["--width", "160", "--height", "120", "--samples", "4"];

    if solve_on_worker {
        let args = [
            &[
                "run",
                "scene.blood",
                "--frame_start",
                "0",
                "--frame_end",
                "9",
            ][..],
            &cloud,
            &size,
        ]
        .concat();
        let run = parse_json(&guard.home.ba(&args, &studio, None), "cloud-only run");
        assert_eq!(run["has_sim_bundle"], true, "{run}");
        assert!(run["sim_bytes"].as_u64().unwrap() > 0, "{run}");
    } else {
        let args = ["--session", "s1", "run", "scene.blood"];
        parse_json(&guard.home.ba(&args, &studio, None), "local run");

        // No worker at all: a sequence must show what single frames show.
        let still = root.join("still.png").to_string_lossy().into_owned();
        let local = root.join("local").to_string_lossy().into_owned();
        for args in [
            ["render.frame", "--frame", "9", "--path", &still],
            ["render.sequence", "--frames", "2,9", "--out_dir", &local],
        ] {
            let args = [&["--session", "s1"][..], &args, &size].concat();
            parse_json(&guard.home.ba(&args, &studio, None), "local render");
        }
        let [early, late] = ["frame_0002.png", "frame_0009.png"].map(|f| Path::new(&local).join(f));
        let moved = changed_share(&early, &late);
        assert!(
            moved > 0.01,
            "the jet stands still in a local sequence: {moved}"
        );
        let drift = changed_share(Path::new(&still), &late);
        assert!(
            drift < 0.001,
            "a sequence and a still disagree on frame 9: {drift}"
        );
    }

    let out_dir = root.join("frames");
    let out_dir_s = out_dir.to_string_lossy().into_owned();
    let args = [
        &[
            "render.sequence",
            "--frames",
            "2,9",
            "--out_dir",
            &out_dir_s,
        ][..],
        &cloud,
        if solve_on_worker { &[] } else { &size },
    ]
    .concat();
    let seq = parse_json(
        &guard.home.ba(&args, &studio, None),
        "cloud-only render.sequence",
    );
    assert_eq!(seq["frames_rendered"], 2);
    let moved = changed_share(
        &out_dir.join("frame_0002.png"),
        &out_dir.join("frame_0009.png"),
    );
    eprintln!("[jet] solved on worker: {solve_on_worker}, changed share: {moved:.4}");
    assert!(moved > 0.01, "the jet stands still on the worker: {moved}");
}

#[test]
fn blood_jet_solved_by_a_cloud_run_keeps_flowing_on_workers() {
    blood_jet_on_cloud_worker("rr-jet-run", true);
}

#[test]
fn blood_jet_solved_in_a_local_session_keeps_flowing_on_workers() {
    blood_jet_on_cloud_worker("rr-jet-local", false);
}
