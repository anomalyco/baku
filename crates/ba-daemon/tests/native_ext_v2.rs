mod common;

use ba_ext::native_v2::{
    OverlayEventV1, decode_ext_list_v2, decode_overlay_v1, decode_panel_v2, encode_overlay_event_v1,
    host_target_triple, target_lib_filenames,
};
use ba_protocol::{Request, Response, write_frame};
use ba_ui_rpc::bku2::{
    self, Action, ActionOp, ChunkAssembler, Control, Frame, Hello, PriorityScheduler, ReplyStatus,
    Topic,
};
use serde_json::{Value, json};
use std::io::Write;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

fn daemon_bin() -> std::path::PathBuf {
    std::env::var_os("BAKU_TEST_DAEMON_BIN")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("BAKU_DAEMON_BIN").filter(|v| !v.is_empty()))
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_BIN_EXE_ba-daemon")))
}

struct ChildGuard(Child);
impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

struct Bku2Client {
    sock: UnixStream,
    sched: PriorityScheduler,
    asm: ChunkAssembler,
}

impl Bku2Client {
    fn connect(sock_path: &Path) -> Self {
        let mut sock = UnixStream::connect(sock_path).unwrap();
        sock.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        sock.set_write_timeout(Some(Duration::from_secs(10))).unwrap();
        sock.write_all(&bku2::MAGIC).unwrap();
        let mut client = Self {
            sock,
            sched: PriorityScheduler::new(),
            asm: ChunkAssembler::new(),
        };
        let hello = Hello {
            proto: bku2::PROTO_VERSION,
            schema_hash: bku2::SCHEMA_HASH,
            caps: 0x0f,
            inline_limit: bku2::DEFAULT_INLINE_LIMIT,
            credit_bytes: bku2::DEFAULT_CREDIT_BYTES,
            auth_cap: Vec::new(),
        };
        client.send(&Frame::Hello(hello));
        let Frame::Hello(_) = client.recv() else {
            panic!("expected server Hello");
        };
        client
    }

    fn send(&mut self, frame: &Frame) {
        self.sched.enqueue(frame).unwrap();
        while let Some(chunk) = self.sched.pop_next_chunk().unwrap() {
            chunk.write_to(&mut self.sock).unwrap();
        }
        self.sock.flush().unwrap();
    }

    fn recv(&mut self) -> Frame {
        loop {
            let (hdr, payload) = bku2::read_chunk_plain(&mut self.sock).unwrap().unwrap();
            #[cfg(unix)]
            let res = self.asm.push_chunk(hdr, &payload, None).unwrap();
            #[cfg(not(unix))]
            let res = self.asm.push_chunk(hdr, &payload).unwrap();
            if let Some(inb) = res {
                return inb.frame;
            }
        }
    }
}

fn blood_version(path: &Path) -> (u32, u32, u32) {
    let out = Command::new(path)
        .arg("--version")
        .output()
        .unwrap_or_else(|e| panic!("failed to run {} --version: {e}", path.display()));
    assert!(
        out.status.success(),
        "{} --version failed: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text
        .lines()
        .find(|l| l.trim_start().starts_with("blood "))
        .unwrap_or_else(|| panic!("unexpected blood --version output: {text:?}"));
    let token = line
        .trim_start_matches("blood")
        .split_whitespace()
        .next()
        .expect("missing version token");
    let mut parts = token.split('.');
    let major = parts
        .next()
        .and_then(|s| s.parse::<u32>().ok())
        .expect("major version");
    let minor = parts
        .next()
        .and_then(|s| s.parse::<u32>().ok())
        .expect("minor version");
    let patch = parts
        .next()
        .map(|s| s.split(|c: char| !c.is_ascii_digit()).next().unwrap_or(""))
        .and_then(|s| s.parse::<u32>().ok())
        .expect("patch version");
    (major, minor, patch)
}

fn find_blood() -> Option<PathBuf> {
    if let Some(explicit) = std::env::var_os("BLOOD_BIN").filter(|v| !v.is_empty()) {
        let path = PathBuf::from(explicit);
        assert!(
            path.is_file(),
            "BLOOD_BIN points to a missing file: {}",
            path.display()
        );
        let version = blood_version(&path);
        assert!(
            version >= (0, 0, 26),
            "BLOOD_BIN {} is blood {}.{}.{}, require >= 0.0.26",
            path.display(),
            version.0,
            version.1,
            version.2
        );
        return Some(path);
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        if dir.as_os_str().is_empty() {
            continue;
        }
        let candidate = dir.join(if cfg!(windows) { "blood.exe" } else { "blood" });
        if candidate.is_file() && blood_version(&candidate) >= (0, 0, 26) {
            return Some(candidate);
        }
    }
    None
}

fn copy_dir(src: &Path, dst: &Path) {
    std::fs::create_dir_all(dst).unwrap();
    for entry in std::fs::read_dir(src).unwrap() {
        let entry = entry.unwrap();
        let target = dst.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

fn compile_ext(out_dir: &Path, source: &str, library: &str) -> PathBuf {
    let blood = find_blood().expect("blood >= 0.0.26 not found via BLOOD_BIN or PATH");
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let ext_crate = manifest_dir.parent().unwrap().join("ba-ext");
    let src_dir = ext_crate.join("testdata").join(source);
    let ext_dir = out_dir.join("extensions").join(source);
    copy_dir(&src_dir, &ext_dir);
    let target = host_target_triple();
    let filename = target_lib_filenames(library, &target)
        .into_iter()
        .next()
        .expect("host target library filename");
    let out_lib = ext_dir.join("lib").join(&target).join(filename);
    std::fs::create_dir_all(out_lib.parent().unwrap()).unwrap();
    let output = Command::new(&blood)
        .args([
            "--no-color",
            "build",
            source,
            "--release",
            "--emit",
            "cdylib",
            "-o",
        ])
        .arg(&out_lib)
        .current_dir(&ext_dir)
        .env("BLOOD_TOOLCHAIN", "local")
        .output()
        .expect("spawn blood build");
    assert!(
        output.status.success(),
        "blood build failed for {source}:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        out_lib.is_file(),
        "blood build did not produce {}",
        out_lib.display()
    );
    ext_dir
}

fn wait_for_socket(sock: &Path) {
    let deadline = Instant::now() + Duration::from_secs(20);
    while Instant::now() < deadline {
        if UnixStream::connect(sock).is_ok() {
            return;
        }
        thread::sleep(Duration::from_millis(25));
    }
    panic!("daemon never listened on {}", sock.display());
}

fn call_cmd(sock: &Path, cmd: &str, params: Value) -> Response {
    let mut stream = ba_protocol::transport::connect(sock).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(180)))
        .unwrap();
    let req = Request {
        id: Some(cmd.to_owned()),
        cmd: cmd.to_owned(),
        params,
        token: None,
        protocol: ba_protocol::PROTOCOL_VERSION,
        extensions: None,
    };
    write_frame(&mut stream, &req).unwrap();
    Response::read(&mut stream, &mut |_| {})
        .unwrap()
        .expect("daemon closed connection")
}

#[test]
fn daemon_bku2_ext_v2_and_rpc_coediting() {
    let Some(_blood) = find_blood() else {
        eprintln!("skipping pure-Blood daemon extension test: blood >= 0.0.26 not found via BLOOD_BIN or PATH");
        return;
    };
    let root = common::root("native-ext-v2");
    let ext_dir = compile_ext(&root, "test_ext", "baku_test_ext");
    let sock = root.join("daemon.sock");
    let blend_path = root.join("persisted.blend");

    let child = Command::new(daemon_bin())
        .args(["--socket", sock.to_str().unwrap(), "--no-gpu", "--idle-shutdown", "0"])
        .env("BA_EXTENSIONS_DIR", ext_dir.parent().unwrap())
        .env("BAKU_RUNTIME_DIR", &root)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn ba-daemon");
    let _guard = ChildGuard(child);
    wait_for_socket(&sock);

    // 1. Connect two BKU2 clients (simulating Studio UI + peer)
    let mut c1 = Bku2Client::connect(&sock);
    let mut c2 = Bku2Client::connect(&sock);
    c2.send(&Frame::Control(Control::Subscribe {
        topic: Topic::ExtState,
        subject: "default".into(),
        max_hz: 120,
        base_rev: 0,
    }));
    // Give server loop a brief moment to register c2's subscription before c1 broadcasts
    thread::sleep(Duration::from_millis(50));

    // 2. List loaded native v2 extensions over BKU2 (BLV2 binary, zero JSON)
    c1.send(&Frame::Action(Action {
        seq: 1,
        trace_id: 10,
        topic: Topic::ExtState,
        coalesce_key: 0,
        idempotency_key: None,
        op: ActionOp::ExtV2List.as_u16(),
        args: Vec::new(),
    }));
    let Frame::Reply(rep) = c1.recv() else {
        panic!("expected Reply for ExtV2List");
    };
    assert_eq!(rep.status, ReplyStatus::Ok);
    let exts = decode_ext_list_v2(rep.value.as_deref().unwrap()).unwrap();
    assert!(exts.iter().any(|e| e.ext_id == "baku.test_ext"));

    // 3. Call op `baku.test_ext.spawn` over BKU2
    c1.send(&Frame::Action(Action {
        seq: 2,
        trace_id: 11,
        topic: Topic::ExtState,
        coalesce_key: 0,
        idempotency_key: None,
        op: ActionOp::ExtOpCall.as_u16(),
        args: bku2::encode_ext_op_call_args("baku.test_ext.spawn", &[]),
    }));
    let Frame::Reply(rep) = c1.recv() else {
        panic!("expected Reply for ExtOpCall");
    };
    assert_eq!(rep.status, ReplyStatus::Ok);
    let mut state = bku2::decode_ext_op_call_reply(rep.value.as_deref().unwrap()).unwrap();
    assert_eq!(state.len(), 20);
    state[4..8].copy_from_slice(&2.5f32.to_le_bytes());

    // 4. Set binary state slot via c1 -> verify c2 receives Topic::ExtState push bit-identically!
    c1.send(&Frame::Action(Action {
        seq: 3,
        trace_id: 12,
        topic: Topic::ExtState,
        coalesce_key: 0,
        idempotency_key: None,
        op: ActionOp::ExtStateSet.as_u16(),
        args: bku2::encode_ext_state_set_args("", "baku.test_ext.box.v1", &state),
    }));
    let Frame::Reply(set_rep) = c1.recv() else {
        panic!("expected Reply for ExtStateSet");
    };
    assert_eq!(set_rep.status, ReplyStatus::Ok);

    let Frame::State(sf) = c2.recv() else {
        panic!("expected State push on c2");
    };
    assert_eq!(sf.topic, Topic::ExtState);
    let entries = bku2::decode_ext_state_sync(&sf.body).unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].slot_id, "baku.test_ext.box.v1");
    assert_eq!(entries[0].bytes, state);

    // 5. Fetch BPN2 panel & BOV1 overlay + drag event over BKU2
    c1.send(&Frame::Action(Action {
        seq: 4,
        trace_id: 13,
        topic: Topic::ExtState,
        coalesce_key: 0,
        idempotency_key: None,
        op: ActionOp::ExtPanelV2.as_u16(),
        args: bku2::encode_ext_panel_v2_args("baku.test_ext.panel", ""),
    }));
    let Frame::Reply(rep) = c1.recv() else {
        panic!("expected Reply for ExtPanelV2");
    };
    let panel = decode_panel_v2(rep.value.as_deref().unwrap()).unwrap();
    assert_eq!(panel.panel_id, "baku.test_ext.panel");

    let evt = encode_overlay_event_v1(&OverlayEventV1 {
        phase: 2,
        flags: 0,
        hit_id: 1,
        pos: [2.0, 0.0, 0.0],
        delta: [0.25, 0.0, 0.0],
        frame: 0.0,
    });
    c1.send(&Frame::Action(Action {
        seq: 5,
        trace_id: 14,
        topic: Topic::ExtState,
        coalesce_key: 0,
        idempotency_key: None,
        op: ActionOp::ExtOverlayV2.as_u16(),
        args: bku2::encode_ext_overlay_v2_args("baku.test_ext.overlay", "", 0.0, &evt),
    }));
    let Frame::Reply(rep) = c1.recv() else {
        panic!("expected Reply for ExtOverlayV2");
    };
    let (bov1, updated) =
        bku2::decode_ext_overlay_v2_reply(rep.value.as_deref().unwrap()).unwrap();
    let _ = decode_overlay_v1(&bov1).unwrap();
    assert_eq!(updated.len(), 20);
    let new_w = f32::from_le_bytes(updated[4..8].try_into().unwrap());
    assert!((new_w - 3.0).abs() < 1e-5);

    // 6. Verify ext.v2.* JSON RPC reads & writes the exact same binary state slot!
    use base64::Engine as _;
    let list_resp = call_cmd(&sock, "ext.v2.list", json!({}));
    assert!(list_resp.ok, "ext.v2.list failed: {:?}", list_resp.error);
    let get_resp = call_cmd(
        &sock,
        "ext.v2.state_get",
        json!({ "entity": "", "slot_id": "baku.test_ext.box.v1" }),
    );
    assert!(get_resp.ok, "ext.v2.state_get failed: {:?}", get_resp.error);
    let get_res = get_resp.result.unwrap();
    let mut got = base64::engine::general_purpose::STANDARD
        .decode(get_res["bytes_b64"].as_str().expect("bytes_b64"))
        .unwrap();
    assert_eq!(got.len(), 20);
    let before_w = f32::from_le_bytes(got[4..8].try_into().unwrap());
    assert!((before_w - 3.0).abs() < 1e-4, "before_w={before_w}");
    got[4..8].copy_from_slice(&4.25f32.to_le_bytes());
    let b64 = base64::engine::general_purpose::STANDARD.encode(&got);
    let set_resp = call_cmd(
        &sock,
        "ext.v2.state_set",
        json!({ "entity": "", "slot_id": "baku.test_ext.box.v1", "bytes": b64 }),
    );
    assert!(set_resp.ok, "ext.v2.state_set failed: {:?}", set_resp.error);
    let call_resp = call_cmd(
        &sock,
        "ext.v2.call",
        json!({ "op": "baku.test_ext.spawn", "bytes": b64 }),
    );
    assert!(call_resp.ok, "ext.v2.call failed: {:?}", call_resp.error);
    let resp_bytes = base64::engine::general_purpose::STANDARD
        .decode(call_resp.result.unwrap()["bytes_b64"].as_str().expect("bytes_b64"))
        .unwrap();
    assert_eq!(resp_bytes.len(), 20);
    let after_w = f32::from_le_bytes(resp_bytes[4..8].try_into().unwrap());
    assert!((after_w - 4.25).abs() < 1e-4, "after_w={after_w}");

    // 7. Save .blend and reopen -> verify binary state_slot persisted losslessly!
    let save_resp = call_cmd(&sock, "session.save", json!({ "path": blend_path }));
    assert!(save_resp.ok, "session.save failed: {:?}", save_resp.error);
    let open_resp = call_cmd(&sock, "session.open", json!({ "path": blend_path }));
    assert!(open_resp.ok, "session.open failed: {:?}", open_resp.error);

    c1.send(&Frame::Action(Action {
        seq: 6,
        trace_id: 15,
        topic: Topic::ExtState,
        coalesce_key: 0,
        idempotency_key: None,
        op: ActionOp::ExtStateGet.as_u16(),
        args: bku2::encode_ext_state_get_args("", "baku.test_ext.box.v1"),
    }));
    let Frame::Reply(rep) = c1.recv() else {
        panic!("expected Reply for ExtStateGet");
    };
    let (found, _h, bytes) =
        bku2::decode_ext_state_get_reply(rep.value.as_deref().unwrap()).unwrap();
    assert!(found);
    assert!((f32::from_le_bytes(bytes[4..8].try_into().unwrap()) - 4.25).abs() < 1e-5);
}

/// A saved actor opens in a daemon that hosts its extension, and a state write
/// over RPC reaches its parts before the reply.
#[test]
fn a_state_write_reaches_a_bound_actor_in_a_session() {
    use ba_core::dom::{Kind, NativeEngine};
    use ba_ffi::{BaStatus, ba_actor_bind, last_error_string};
    let Some(_blood) = find_blood() else {
        eprintln!("skipping pure-Blood daemon extension test: blood >= 0.0.26 not found via BLOOD_BIN or PATH");
        return;
    };
    let root = common::root("native-ext-actor");
    let ext_dir = compile_ext(&root, "actor_ext", "baku_test_actor");
    let blend_path = root.join("actor.blend");
    ba_ffi::load_extension_paths(std::slice::from_ref(&ext_dir)).unwrap();
    let mut engine = NativeEngine::new().unwrap();
    let (status, _) = ba_ffi::with_engine_scene(&mut engine, |scene| unsafe {
        ba_actor_bind(
            scene,
            c"Leaner".as_ptr(),
            c"baku.test_actor.eval".as_ptr(),
            std::ptr::null(),
            0,
            std::ptr::null_mut(),
        )
    });
    assert_eq!(status, BaStatus::Ok, "{}", last_error_string());
    engine.save(&blend_path).unwrap();

    let sock = root.join("daemon.sock");
    let child = Command::new(daemon_bin())
        .args(["--socket", sock.to_str().unwrap(), "--no-gpu", "--idle-shutdown", "0"])
        .env("BA_EXTENSIONS_DIR", ext_dir.parent().unwrap())
        .env("BAKU_RUNTIME_DIR", &root)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn ba-daemon");
    let _guard = ChildGuard(child);
    wait_for_socket(&sock);
    let opened = call_cmd(&sock, "session.open", json!({ "path": blend_path }));
    assert!(opened.ok, "session.open failed: {:?}", opened.error);

    // Magic, 12 strands, 6 keys, length.
    let state: Vec<u8> = [0x314C_4146u32, 12, 6, 0.35f32.to_bits()]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut client = Bku2Client::connect(&sock);
    client.send(&Frame::Action(Action {
        seq: 1,
        trace_id: 1,
        topic: Topic::ExtState,
        coalesce_key: 0,
        idempotency_key: None,
        op: ActionOp::ExtStateSet.as_u16(),
        args: bku2::encode_ext_state_set_args("Leaner", "baku.test_actor.v1", &state),
    }));
    let Frame::Reply(reply) = client.recv() else {
        panic!("expected Reply for ExtStateSet");
    };
    assert_eq!(reply.status, ReplyStatus::Ok);

    let saved = call_cmd(&sock, "session.save", json!({ "path": blend_path }));
    assert!(saved.ok, "session.save failed: {:?}", saved.error);
    let engine = NativeEngine::open(&blend_path).unwrap();
    let strands = engine
        .find(Kind::Object, "Leaner.Strands")
        .and_then(|object| engine.ptr(object, "data"))
        .unwrap()
        .unwrap();
    let radii = engine.curves_attribute_get_floats(strands, "radius", 1).unwrap();
    assert_eq!(radii.len(), 12 * 6);
}

/// The path of `ba run`: a program keys an actor in a live session, a later
/// program finds every frame as keyed, and file N of a sequence shows frame N.
#[test]
fn a_program_keys_an_actor_and_each_frame_shows_its_own_keys() {
    let Some(_blood) = find_blood() else {
        eprintln!("skipping pure-Blood daemon extension test: blood >= 0.0.26 not found via BLOOD_BIN or PATH");
        return;
    };
    let root = common::root("native-ext-program");
    let ext_dir = compile_ext(&root, "actor_ext", "baku_test_actor");
    let cache = root.join("blood-cache");
    std::fs::create_dir_all(&cache).unwrap();
    let plugin = cache.join(format!("{}.{}", "a".repeat(64), std::env::consts::DLL_EXTENSION));
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let built = Command::new("cc")
        .args(["-std=c11", "-shared", "-fPIC", "-O1", "-Wall", "-Wextra", "-Werror", "-I"])
        .arg(crates.join("ba-ffi/include"))
        .arg(crates.join("ba-daemon/tests/fixtures/actor_program.c"))
        .arg("-o")
        .arg(&plugin)
        .status()
        .unwrap();
    assert!(built.success());

    let sock = root.join("daemon.sock");
    let child = Command::new(daemon_bin())
        .args(["--socket", sock.to_str().unwrap(), "--no-gpu", "--idle-shutdown", "0"])
        .env("BA_EXTENSIONS_DIR", ext_dir.parent().unwrap())
        .env("BAKU_RUNTIME_DIR", &root)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn ba-daemon");
    let _guard = ChildGuard(child);
    wait_for_socket(&sock);
    for run in ["keying", "a later program"] {
        let done = call_cmd(&sock, "program.run", json!({ "plugin": plugin }));
        assert!(done.ok, "{run}: {:?}", done.error);
    }

    if ba_core::cycles_live::discover_worker(&[]).is_err() {
        eprintln!("skipping the rendered half: ba-cycles-worker not configured");
        return;
    }
    let frames = root.join("frames");
    let done = call_cmd(
        &sock,
        "program.run",
        json!({ "plugin": plugin, "denoise": false, "post_render": { "device": "CPU", "sequence":
            { "out_dir": frames, "frames": 6, "width": 96, "height": 72, "samples": 8 } } }),
    );
    assert!(done.ok, "sequence: {:?}", done.error);
    let shots: Vec<_> = (1..=6)
        .map(|n| image::open(frames.join(format!("frame_{n:04}.png"))).unwrap().to_rgb8())
        .collect();
    let steps: Vec<f64> = shots
        .windows(2)
        .map(|w| {
            let apart = |(a, b): (&u8, &u8)| f64::from(a.abs_diff(*b));
            w[0].iter().zip(w[1].iter()).map(apart).sum::<f64>() / w[0].len() as f64
        })
        .collect();
    // From file 3 to file 4, and nowhere else.
    for (i, &step) in steps.iter().enumerate() {
        assert_eq!(i == 2, step > steps[2] * 0.5, "{steps:?}");
    }
}
