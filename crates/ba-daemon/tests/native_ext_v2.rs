#![cfg(feature = "script")]
mod common;

use ba_ext::native_v2::{
    OverlayEventV1, decode_ext_list_v2, decode_overlay_v1, decode_panel_v2, encode_overlay_event_v1,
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

const BIN: &str = env!("CARGO_BIN_EXE_ba-daemon");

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

fn compile_ext(out_dir: &Path, source: &str, library: &str) -> PathBuf {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let ext_crate = manifest_dir.parent().unwrap().join("ba-ext");
    let include_dir = ext_crate.join("include");
    let src_dir = ext_crate.join("testdata").join(source);
    let ext_dir = out_dir.join("extensions").join(source);
    std::fs::create_dir_all(&ext_dir).unwrap();
    std::fs::copy(src_dir.join("extension.toml"), ext_dir.join("extension.toml")).unwrap();
    let out_lib = ext_dir.join(format!(
        "{}{library}.{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_EXTENSION
    ));
    let st = Command::new("cc")
        .args(["-shared", "-fPIC", "-O2", "-I"])
        .arg(&include_dir)
        .arg("-I")
        .arg(manifest_dir.parent().unwrap().join("ba-ffi/include"))
        .arg(src_dir.join(format!("{source}.c")))
        .arg("-o")
        .arg(&out_lib)
        .arg("-lm")
        .status()
        .unwrap();
    assert!(st.success());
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
        .set_read_timeout(Some(Duration::from_secs(20)))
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
fn daemon_bku2_ext_v2_and_psychoscript_coediting() {
    let root = common::root("native-ext-v2");
    let ext_dir = compile_ext(&root, "test_ext", "baku_test_ext");
    let sock = root.join("daemon.sock");
    let blend_path = root.join("persisted.blend");

    let child = Command::new(BIN)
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

    // 6. Verify Psychoscript (`ba script`) reads & writes the exact same binary state slot via Uint8Array!
    let script_resp = call_cmd(
        &sock,
        "script.run",
        json!({
            "code": r#"
                const list = ba.ext.list();
                const got = ba.ext.getState("", "baku.test_ext.box.v1");
                if (!(got instanceof Uint8Array) || got.length !== 20) throw new Error("bad state len");
                const dv = new DataView(got.buffer, got.byteOffset, got.byteLength);
                const beforeW = dv.getFloat32(4, true);
                dv.setFloat32(4, 4.25, true);
                ba.ext.setState("", "baku.test_ext.box.v1", got);
                const resp = ba.ext.call("baku.test_ext.spawn", got);
                const rdv = new DataView(resp.buffer, resp.byteOffset, resp.byteLength);
                return { exts: list.map(e => e.id), beforeW, afterW: rdv.getFloat32(4, true), respLen: resp.length };
            "#
        }),
    );
    assert!(script_resp.ok, "script.run failed: {:?}", script_resp.error);
    let res = script_resp.result.unwrap();
    let out = if !res["result"].is_null() { &res["result"] } else { &res["value"] };
    assert!((out["beforeW"].as_f64().unwrap() - 3.0).abs() < 1e-4);
    assert!((out["afterW"].as_f64().unwrap() - 4.25).abs() < 1e-4);
    assert_eq!(out["respLen"].as_u64().unwrap(), 20);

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

/// A saved actor opens in a daemon that hosts its extension: it follows the
/// frame, and a state write over RPC reaches its parts before the reply.
#[test]
fn a_bound_actor_follows_frames_and_state_writes_in_a_session() {
    use ba_ffi::{BaStatus, ba_actor_bind, ba_actor_channel_keys, last_error_string};
    let root = common::root("native-ext-actor");
    let ext_dir = compile_ext(&root, "actor_ext", "baku_test_actor");
    let blend_path = root.join("actor.blend");
    ba_ffi::load_extension_paths(std::slice::from_ref(&ext_dir)).unwrap();
    let mut engine = ba_core::dom::NativeEngine::new().unwrap();
    let (statuses, _) = ba_ffi::with_engine_scene(&mut engine, |scene| unsafe {
        let bound = ba_actor_bind(
            scene,
            c"Leaner".as_ptr(),
            c"baku.test_actor.eval".as_ptr(),
            std::ptr::null(),
            0,
            std::ptr::null_mut(),
        );
        let (frames, values) = ([1f32, 11.], [0f32, 0., 0., 0., 1., 0., 0., 0.]);
        let keyed = ba_actor_channel_keys(
            scene,
            c"Leaner".as_ptr(),
            c"sway".as_ptr(),
            0,
            frames.as_ptr(),
            values.as_ptr(),
            std::ptr::null(),
            frames.len(),
            0,
        );
        [bound, keyed]
    });
    assert_eq!(statuses, [BaStatus::Ok; 2], "{}", last_error_string());
    engine.save(&blend_path).unwrap();

    let sock = root.join("daemon.sock");
    let child = Command::new(BIN)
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

    let run = call_cmd(
        &sock,
        "script.run",
        json!({
            "code": r#"
                const widest = () => {
                    const vertices = D.objects.get("Leaner.Body").data.vertices;
                    const co = new Float32Array(vertices.length * 3);
                    vertices.foreach_get("co", co);
                    return co.reduce((most, v, i) => i % 3 ? most : Math.max(most, v), -Infinity);
                };
                C.scene.frame_set(1);
                const rest = widest();
                C.scene.frame_set(11);
                const leaning = widest();
                const slot = "baku.test_actor.v1";
                const state = ba.ext.getState("Leaner", slot);
                new DataView(state.buffer, state.byteOffset, state.byteLength).setUint32(4, 12, true);
                ba.ext.setState("Leaner", slot, state);
                return { rest, leaning };
            "#
        }),
    );
    assert!(run.ok, "script.run failed: {:?}", run.error);
    let result = run.result.unwrap();
    let out = if result["result"].is_null() { &result["value"] } else { &result["result"] };
    let number = |key: &str| out[key].as_f64().unwrap_or_else(|| panic!("{key} in {out}"));
    assert!((number("rest") - 1.).abs() < 1e-3, "{out}");
    assert!(number("leaning") > number("rest") + 0.2, "{out}");

    let saved = call_cmd(&sock, "session.save", json!({ "path": blend_path }));
    assert!(saved.ok, "session.save failed: {:?}", saved.error);
    let engine = ba_core::dom::NativeEngine::open(&blend_path).unwrap();
    let strands = engine
        .find(ba_core::dom::Kind::Object, "Leaner.Strands")
        .and_then(|object| engine.ptr(object, "data"))
        .unwrap()
        .unwrap();
    let radii = engine.curves_attribute_get_floats(strands, "radius", 1).unwrap();
    assert_eq!(radii.len(), 12 * 6);
}
