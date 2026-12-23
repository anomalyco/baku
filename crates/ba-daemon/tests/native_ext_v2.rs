#![cfg(feature = "script")]
mod common;

use ba_ext::native_v2::{
    OverlayEventV1, decode_ext_list_v2, decode_overlay_v1, decode_panel_v2, encode_overlay_event_v1,
};
use ba_protocol::{Request, Response, write_frame};
use ba_ui_rpc::bku2::{
    self, ACT_EXT_OP_CALL, ACT_EXT_OVERLAY_V2, ACT_EXT_PANEL_V2, ACT_EXT_STATE_GET,
    ACT_EXT_STATE_SET, ACT_EXT_V2_LIST, ActionFrame, Control, FRAME_ACTION, FRAME_CONTROL,
    FRAME_HELLO, FRAME_REPLY, FRAME_STATE, Hello, PRIO_CONTROL, PRIO_INTERACTIVE, ReplyFrame,
    StateFrame, TOPIC_EXT_STATE,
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

fn compile_test_ext(out_dir: &Path) -> PathBuf {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let ext_crate = manifest_dir.parent().unwrap().join("ba-ext");
    let include_dir = ext_crate.join("include");
    let src_dir = ext_crate.join("testdata/test_ext");
    let ext_dir = out_dir.join("test_ext");
    std::fs::create_dir_all(&ext_dir).unwrap();
    std::fs::copy(src_dir.join("extension.toml"), ext_dir.join("extension.toml")).unwrap();
    let out_lib = ext_dir.join(format!(
        "{}baku_test_ext.{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_EXTENSION
    ));
    let st = Command::new("cc")
        .args(["-shared", "-fPIC", "-O2", "-I"])
        .arg(&include_dir)
        .arg(src_dir.join("test_ext.c"))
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

fn open_bku2(sock: &Path) -> UnixStream {
    let mut s = UnixStream::connect(sock).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    s.set_write_timeout(Some(Duration::from_secs(10))).unwrap();
    s.write_all(&bku2::MAGIC).unwrap();
    let hello = Hello {
        proto: bku2::PROTO_VERSION,
        schema_hash: bku2::SCHEMA_HASH,
        caps: 0x0f,
        inline_limit: bku2::DEFAULT_INLINE_LIMIT,
        credit_bytes: bku2::DEFAULT_CREDIT_BYTES,
        auth_cap: Vec::new(),
    };
    bku2::write_frame(&mut s, FRAME_HELLO, PRIO_CONTROL, 0, 1, &hello.encode()).unwrap();
    let (k, p) = bku2::read_frame(&mut s).unwrap().unwrap();
    assert_eq!(k, FRAME_HELLO);
    let _ = Hello::decode(&p).unwrap();
    s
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
    let ext_dir = compile_test_ext(&root);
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
    let mut c1 = open_bku2(&sock);
    let mut c2 = open_bku2(&sock);
    let sub = Control::Subscribe {
        topic: TOPIC_EXT_STATE,
        subject: "default".into(),
        max_hz: 120,
        base_rev: 0,
    };
    bku2::write_frame(&mut c2, FRAME_CONTROL, PRIO_CONTROL, 0, 2, &sub.encode()).unwrap();
    // Give server loop a brief moment to register c2's subscription before c1 broadcasts
    thread::sleep(Duration::from_millis(50));

    // 2. List loaded native v2 extensions over BKU2 (BLV2 binary, zero JSON)
    let list_act = ActionFrame {
        seq: 1,
        trace_id: 10,
        topic: TOPIC_EXT_STATE,
        coalesce_key: 0,
        idempotency_key: None,
        op: ACT_EXT_V2_LIST,
        args: Vec::new(),
    };
    bku2::write_frame(&mut c1, FRAME_ACTION, PRIO_INTERACTIVE, 1, 2, &list_act.encode()).unwrap();
    let (k, p) = bku2::read_frame(&mut c1).unwrap().unwrap();
    assert_eq!(k, FRAME_REPLY);
    let rep = ReplyFrame::decode(&p).unwrap();
    assert_eq!(rep.status, 0);
    let exts = decode_ext_list_v2(rep.value.as_deref().unwrap()).unwrap();
    assert!(exts.iter().any(|e| e.ext_id == "baku.test_ext"));

    // 3. Call op `baku.test_ext.spawn` over BKU2
    let spawn_act = ActionFrame {
        seq: 2,
        trace_id: 11,
        topic: TOPIC_EXT_STATE,
        coalesce_key: 0,
        idempotency_key: None,
        op: ACT_EXT_OP_CALL,
        args: bku2::encode_ext_op_call_args("baku.test_ext.spawn", &[]),
    };
    bku2::write_frame(&mut c1, FRAME_ACTION, PRIO_INTERACTIVE, 1, 3, &spawn_act.encode()).unwrap();
    let (_, p) = bku2::read_frame(&mut c1).unwrap().unwrap();
    let rep = ReplyFrame::decode(&p).unwrap();
    let mut state = bku2::decode_ext_op_call_reply(rep.value.as_deref().unwrap()).unwrap();
    assert_eq!(state.len(), 20);
    state[4..8].copy_from_slice(&2.5f32.to_le_bytes());

    // 4. Set binary state slot via c1 -> verify c2 receives TOPIC_EXT_STATE push bit-identically!
    let set_act = ActionFrame {
        seq: 3,
        trace_id: 12,
        topic: TOPIC_EXT_STATE,
        coalesce_key: 0,
        idempotency_key: None,
        op: ACT_EXT_STATE_SET,
        args: bku2::encode_ext_state_set_args("", "baku.test_ext.box.v1", &state),
    };
    bku2::write_frame(&mut c1, FRAME_ACTION, PRIO_INTERACTIVE, 1, 4, &set_act.encode()).unwrap();
    let (_, p) = bku2::read_frame(&mut c1).unwrap().unwrap();
    let set_rep = ReplyFrame::decode(&p).unwrap();
    assert_eq!(set_rep.status, 0);

    let (pk, pp) = bku2::read_frame(&mut c2).unwrap().unwrap();
    assert_eq!(pk, FRAME_STATE);
    let sf = StateFrame::decode(&pp).unwrap();
    assert_eq!(sf.topic, TOPIC_EXT_STATE);
    let entries = bku2::decode_ext_state_sync(&sf.body).unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].slot_id, "baku.test_ext.box.v1");
    assert_eq!(entries[0].bytes, state);

    // 5. Fetch BPN2 panel & BOV1 overlay + drag event over BKU2
    let pan_act = ActionFrame {
        seq: 4,
        trace_id: 13,
        topic: TOPIC_EXT_STATE,
        coalesce_key: 0,
        idempotency_key: None,
        op: ACT_EXT_PANEL_V2,
        args: bku2::encode_ext_panel_v2_args("baku.test_ext.panel", ""),
    };
    bku2::write_frame(&mut c1, FRAME_ACTION, PRIO_INTERACTIVE, 1, 5, &pan_act.encode()).unwrap();
    let (_, p) = bku2::read_frame(&mut c1).unwrap().unwrap();
    let panel = decode_panel_v2(ReplyFrame::decode(&p).unwrap().value.as_deref().unwrap()).unwrap();
    assert_eq!(panel.panel_id, "baku.test_ext.panel");

    let evt = encode_overlay_event_v1(&OverlayEventV1 {
        phase: 2,
        flags: 0,
        hit_id: 1,
        pos: [2.0, 0.0, 0.0],
        delta: [0.25, 0.0, 0.0],
        frame: 0.0,
    });
    let ov_act = ActionFrame {
        seq: 5,
        trace_id: 14,
        topic: TOPIC_EXT_STATE,
        coalesce_key: 0,
        idempotency_key: None,
        op: ACT_EXT_OVERLAY_V2,
        args: bku2::encode_ext_overlay_v2_args("baku.test_ext.overlay", "", 0.0, &evt),
    };
    bku2::write_frame(&mut c1, FRAME_ACTION, PRIO_INTERACTIVE, 1, 6, &ov_act.encode()).unwrap();
    let (_, p) = bku2::read_frame(&mut c1).unwrap().unwrap();
    let (bov1, updated) =
        bku2::decode_ext_overlay_v2_reply(ReplyFrame::decode(&p).unwrap().value.as_deref().unwrap())
            .unwrap();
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

    let get_act = ActionFrame {
        seq: 6,
        trace_id: 15,
        topic: TOPIC_EXT_STATE,
        coalesce_key: 0,
        idempotency_key: None,
        op: ACT_EXT_STATE_GET,
        args: bku2::encode_ext_state_get_args("", "baku.test_ext.box.v1"),
    };
    bku2::write_frame(&mut c1, FRAME_ACTION, PRIO_INTERACTIVE, 1, 7, &get_act.encode()).unwrap();
    let (_, p) = bku2::read_frame(&mut c1).unwrap().unwrap();
    let (found, _h, bytes) =
        bku2::decode_ext_state_get_reply(ReplyFrame::decode(&p).unwrap().value.as_deref().unwrap())
            .unwrap();
    assert!(found);
    assert!((f32::from_le_bytes(bytes[4..8].try_into().unwrap()) - 4.25).abs() < 1e-5);
}