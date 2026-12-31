//! T21: MCP stdio JSON-RPC (compact catalog, modern stateless era, pooled sessions and keys),
//! BKU1 binary RPC over the daemon session socket, session watch (BKU1 + legacy JSON) and the
//! session observe CLI. Zero internal Baku crate imports; every check is a real runtime call
//! against `ba`/`ba-daemon` from `BA_TEAR_BIN_DIR`.
//!
//! Property coverage:
//! - P-BB-21-1: MCP legacy framing, JSON-RPC 2.0 errors and clean stdio shutdown.
//! - P-BB-21-2: MCP modern/stateless era metadata, discover/list result envelope, era isolation.
//! - P-BB-21-3: MCP compact tools: real Blood build, scene inspect, workbench image attachment.
//! - P-BB-21-4: compact path confinement, image/read/ls, guide discovery and save_script bounds.
//! - P-BB-21-5: pooled sessions: named reuse, lazy pending resets, keyed replay/clash, reconnect.
//! - P-BB-21-6: strict no-start, fixed socket identity, broken config never poisons a key.
//! - P-BB-21-7: BKU1 SessionInfo, RenderFrame (workbench + cache), ProgramRun + compile errors.
//! - P-BB-21-8: BKU1 malformed headers/flags/reserved/trailing/truncation and fragmented writes.
//! - P-BB-21-9: BKU1 SceneSnapshot/Watch patches/SetFrame/delete/heartbeat vs legacy JSON.
//! - P-BB-21-10: session list/watch CLI JSON+binary agreement, flag parsing, stale broker, preview.
#![cfg(unix)]

use ba_tear_bb::locks::{is_flock_held, life_lock_path, lock_holder_pid, session_record_path};
use ba_tear_bb::oracles::{read_image, write_solid_png};
use ba_tear_bb::{
    Bku1Client, Bku1Frame, Bku1Reader, Bku1Writer, Daemon, DaemonOpts, McpClient,
    Sandbox, SandboxOpts, bb_property, read_frame, require_blood, require_gpu, run_command,
    wait_until, write_frame,
};
use base64::Engine;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{self, Read, Write};
use std::os::unix::fs::symlink;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use tear_pbt::prelude::*;

const COMPACT_INSTRUCTIONS: &str = "Baku 3D MCP (4 tools, native ba-core). Start with ba_guide({topic:'shape'|'shaders'|'rig'|'scene'|'lookdev'}). Use ba_run({code,in,render,views:'four_angles'|'orbit'|'ortho3',device:'GPU'}) to import (.blend/.glb/.obj/.stl), build, run native GPU cloth/fluid/rigid, QA, and render (attaches PNG). Use ba_call({command,params,args}) for QA/diff/lint (render.contact_sheet, image.diff, image.stats, scene.lint, scene.overlaps, scene.validate, scene.inspect, spatial.clearance, spatial.section, mesh.compare, mesh.inspect, snapshot.save/diff/restore, camera.fit/project) plus asset/fluid/cloth/rigid/softbody/bake/texture/edit/farm/ext/session. Use ba_status for status/sessions/gpu/jobs/wait/cancel/image/ls/read.";

const SCENE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let m = s.material("Red", baku.pbr(0.8, 0.1, 0.1, 0.0, 0.5))?
    let _ = s.box("Crate", 1.0, 2.0, 0.5)?.at(0.0, 0.0, 1.0)?.mat(m)?
    s.light(baku.point(500.0, 0.1).at(2.0, -2.0, 3.0))?
    s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(3.0, -3.0, 2.5).look_at(0.0, 0.0, 0.5) })?
}
"#;

const WATCH_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let m = s.material("Red", baku.pbr(0.8, 0.1, 0.1, 0.0, 0.5))?
    let _ = s.box("BoxA", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.0)?.mat(m)?
    let _ = s.sphere("BallB", 0.5, 12u32)?.at(2.0, 0.0, 0.0)?
    s.light(baku.point(500.0, 0.1).at(2.0, -2.0, 3.0))?
    s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(3.0, -3.0, 2.5).look_at(0.0, 0.0, 0.5) })?
}
"#;

const MOVE_BOX_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let o = s.object("BoxA")?
    let _ = o.at(1.5, 0.0, 0.0)?
}
"#;

const ADD_BOX_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let m = s.material("Blue", baku.pbr(0.1, 0.2, 0.9, 0.0, 0.4))?
    let _ = s.box("BoxC", 0.5, 0.5, 0.5)?.at(0.0, 1.0, 0.0)?.mat(m)?
}
"#;

const DELETE_BALL_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let ball = s.object("BallB")?
    ball.delete()?
}
"#;

// ---------------------------------------------------------------------------
// Shared MCP / socket helpers
// ---------------------------------------------------------------------------

fn start_mcp(sb: &Sandbox, args: &[&str], env: &[(&str, &str)]) -> McpClient {
    let mut cmd = sb.ba_cmd();
    cmd.arg("mcp");
    cmd.args(args);
    for (k, v) in env {
        cmd.env(k, v);
    }
    McpClient::spawn(cmd).expect("spawn ba mcp")
}

fn modern_meta() -> Value {
    json!({
        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientCapabilities": {},
        "io.modelcontextprotocol/clientInfo": {"name": "ba-tear-bb", "version": "0.1.0"}
    })
}

fn meta_with(version: &str, caps: bool) -> Value {
    let mut meta = json!({
        "io.modelcontextprotocol/protocolVersion": version,
        "io.modelcontextprotocol/clientInfo": {"name": "ba-tear-bb", "version": "0.1.0"}
    });
    if caps {
        meta["io.modelcontextprotocol/clientCapabilities"] = json!({});
    }
    meta
}

fn modern_request(client: &mut McpClient, method: &str, mut params: Value) -> Value {
    if !params.is_object() {
        params = json!({});
    }
    params["_meta"] = modern_meta();
    client.request(method, params).expect("modern mcp request")
}

fn mcp_tool_raw(client: &mut McpClient, name: &str, arguments: Value) -> Value {
    let resp = client
        .request("tools/call", json!({"name": name, "arguments": arguments}))
        .expect("tools/call");
    assert!(
        resp.get("error").is_none(),
        "tools/call protocol error: {resp}"
    );
    resp["result"].clone()
}

fn mcp_modern_tool_raw(client: &mut McpClient, name: &str, arguments: Value) -> Value {
    let resp = modern_request(
        client,
        "tools/call",
        json!({"name": name, "arguments": arguments}),
    );
    assert!(
        resp.get("error").is_none(),
        "modern tools/call protocol error: {resp}"
    );
    resp["result"].clone()
}

fn mcp_modern_tool(client: &mut McpClient, name: &str, arguments: Value) -> Value {
    let resp = modern_request(
        client,
        "tools/call",
        json!({"name": name, "arguments": arguments}),
    );
    assert!(resp.get("error").is_none(), "protocol error: {resp}");
    resp["result"].clone()
}

fn compact_text(res: &Value) -> &str {
    res["content"][0]["text"].as_str().unwrap_or("")
}

fn compact_json(res: &Value) -> Value {
    let text = compact_text(res);
    serde_json::from_str(text)
        .unwrap_or_else(|e| panic!("compact text is not JSON ({e}): {text:?} in {res}"))
}

fn compact_err_code(res: &Value) -> String {
    let v = compact_json(res);
    v["error"]["code"]
        .as_str()
        .or_else(|| v["code"].as_str())
        .unwrap_or("")
        .to_owned()
}

fn tool_error_code(res: &Value) -> Option<String> {
    if res["isError"].as_bool() == Some(true) {
        res["structuredContent"]["code"].as_str().map(str::to_owned)
    } else {
        None
    }
}

fn tool_structured(res: &Value) -> &Value {
    assert_ne!(
        res["isError"].as_bool(),
        Some(true),
        "unexpected tool error: {res}"
    );
    &res["structuredContent"]
}

fn raw_unix(socket: &Path) -> UnixStream {
    let stream = UnixStream::connect(socket).expect("connect raw unix socket");
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .expect("read timeout");
    stream
        .set_write_timeout(Some(Duration::from_secs(10)))
        .expect("write timeout");
    stream
}

fn read_bku1_reply(stream: &mut UnixStream) -> anyhow::Result<Bku1Frame> {
    Bku1Frame::read_from(stream)?
        .ok_or_else(|| anyhow::anyhow!("BKU1 socket closed without a frame"))
}

fn routed_body(token: Option<&str>, payload: &[u8]) -> (u8, Vec<u8>) {
    match token {
        Some(tok) => {
            let mut w = Bku1Writer::new();
            w.str(tok);
            w.raw(payload);
            (1, w.finish())
        }
        None => (0, payload.to_vec()),
    }
}

fn bku1_call(
    socket: &Path,
    op: u8,
    id: u32,
    token: Option<&str>,
    payload: &[u8],
) -> anyhow::Result<Bku1Frame> {
    let mut client = Bku1Client::connect(socket, None)?;
    client.send(op, id, token, payload)?;
    client
        .recv()?
        .ok_or_else(|| anyhow::anyhow!("no BKU1 reply"))
}

fn bku1_frame_chunked(
    socket: &Path,
    op: u8,
    id: u32,
    token: Option<&str>,
    payload: &[u8],
) -> anyhow::Result<Bku1Frame> {
    let mut stream = raw_unix(socket);
    let (flags, body) = routed_body(token, payload);
    let frame = Bku1Frame {
        op,
        flags,
        reserved: 0,
        id,
        body,
    };
    stream.write_all(b"BK")?;
    stream.flush()?;
    stream.write_all(b"U1")?;
    stream.flush()?;
    let encoded = frame.encode();
    let (chunks, rest) = encoded.as_chunks::<4>();
    for part in chunks {
        stream.write_all(part)?;
        stream.flush()?;
    }
    if !rest.is_empty() {
        stream.write_all(rest)?;
        stream.flush()?;
    }
    read_bku1_reply(&mut stream)
}

const BKU2_SCHEMA: &[u8; 32] = b"BKU2_BSG1_BMOT1_V2_SCHEMA_000001";

fn bku2_send_chunk(
    stream: &mut UnixStream,
    frame_kind: u8,
    prio: u8,
    lane: u8,
    stream_id: u32,
    payload: &[u8],
) -> anyhow::Result<()> {
    let len = u32::try_from(payload.len())?;
    let mut header = [0u8; 12];
    header[0] = frame_kind;
    header[1] = prio;
    header[2] = 0x03;
    header[3] = lane;
    header[4..8].copy_from_slice(&stream_id.to_le_bytes());
    header[8..12].copy_from_slice(&len.to_le_bytes());
    stream.write_all(&header)?;
    stream.write_all(payload)?;
    stream.flush()?;
    Ok(())
}

fn bku2_read_chunk(stream: &mut UnixStream) -> anyhow::Result<(u8, u8, Vec<u8>)> {
    let mut header = [0u8; 12];
    stream.read_exact(&mut header)?;
    let frame_kind = header[0];
    let flags = header[2];
    let len = u32::from_le_bytes(header[8..12].try_into()?);
    let mut payload = vec![0u8; len as usize];
    stream.read_exact(&mut payload)?;
    Ok((frame_kind, flags, payload))
}

fn bku2_send_hello(stream: &mut UnixStream, token: &str) -> anyhow::Result<()> {
    let mut w = Bku1Writer::new();
    w.u32(2);
    w.raw(BKU2_SCHEMA);
    w.u32(0x0c);
    w.u32(32_768);
    w.u64(16_777_216);
    w.bytes(token.as_bytes());
    let payload = w.finish();
    stream.write_all(b"BKU2")?;
    bku2_send_chunk(stream, 1, 100, 0, 1, &payload)
}

fn bku2_handshake(socket: &Path, token: &str) -> anyhow::Result<UnixStream> {
    let mut stream = raw_unix(socket);
    bku2_send_hello(&mut stream, token)?;
    let (kind, flags, payload) = bku2_read_chunk(&mut stream)?;
    assert_eq!(kind, 1, "P-BB-21-12: server Hello frame_kind: {kind}");
    assert_eq!(
        flags & 0x03,
        0x03,
        "P-BB-21-12: server Hello must arrive as one chunk: flags=0x{flags:02x}"
    );
    let mut r = Bku1Reader::new(&payload);
    let proto = r.u32()?;
    let schema = r.take(32)?;
    let caps = r.u32()?;
    let inline_limit = r.u32()?;
    let credit = r.u64()?;
    let auth_cap = r.bytes()?;
    assert_eq!(r.remaining(), 0, "P-BB-21-12: trailing bytes in server Hello");
    assert_eq!(proto, 2, "P-BB-21-12: server Hello proto");
    assert_eq!(schema, &BKU2_SCHEMA[..], "P-BB-21-12: server Hello schema hash");
    assert_eq!(caps, 0x0c, "P-BB-21-12: server Hello negotiated caps");
    assert_eq!(inline_limit, 32_768, "P-BB-21-12: server Hello inline_limit");
    assert_eq!(
        credit, 16_777_216,
        "P-BB-21-12: server Hello credit_bytes must be the exact 16 MiB default"
    );
    assert!(auth_cap.is_empty(), "P-BB-21-12: server Hello auth_cap");
    Ok(stream)
}

fn bku2_meta_pair(a: &str, b: &str) -> Vec<u8> {
    let mut w = Bku1Writer::new();
    w.str(a);
    w.str(b);
    w.finish()
}

fn bku2_send_credit(stream: &mut UnixStream, bytes: u64) -> anyhow::Result<()> {
    let mut w = Bku1Writer::new();
    w.u8(4);
    w.u64(bytes);
    bku2_send_chunk(stream, 2, 100, 0, 2, &w.finish())
}

fn bku2_send_ephemeral(
    stream: &mut UnixStream,
    kind: u8,
    topic: u8,
    meta: &[u8],
    data: &[u8],
) -> anyhow::Result<()> {
    let seq = u64::from(kind);
    let mut w = Bku1Writer::new();
    w.u8(topic);
    w.u32(0);
    w.u64(seq);
    w.u64(0);
    w.u64(seq);
    w.u8(kind);
    w.bytes(meta);
    w.u8(0);
    w.bytes(data);
    let payload = w.finish();
    let (prio, lane) = if matches!(kind, 5 | 6) {
        (80, 1)
    } else {
        (40, 2)
    };
    bku2_send_chunk(stream, 6, prio, lane, 2 + u32::from(kind), &payload)
}

fn bku2_send_ext_v2_list(stream: &mut UnixStream, seq: u64) -> anyhow::Result<()> {
    let mut w = Bku1Writer::new();
    w.u64(seq);
    w.u64(seq);
    w.u8(1);
    w.u32(0);
    w.u8(0);
    w.u16(19);
    w.u32(0);
    bku2_send_chunk(stream, 7, 80, 1, 10, &w.finish())
}

fn bku2_read_reply_seq(stream: &mut UnixStream) -> anyhow::Result<u64> {
    loop {
        let (kind, flags, payload) = bku2_read_chunk(stream)?;
        if kind != 8 {
            continue;
        }
        assert_eq!(
            flags & 0x03,
            0x03,
            "P-BB-21-12: Reply must arrive as one chunk: flags=0x{flags:02x}"
        );
        let mut r = Bku1Reader::new(&payload);
        let seq = r.u64()?;
        let _trace = r.u64()?;
        let _rev = r.u64()?;
        let status = r.u8()?;
        assert!(status <= 3, "P-BB-21-12: unknown Reply status {status}");
        match r.u8()? {
            0 => {}
            1 => {
                let _code = r.str()?;
                let _message = r.str()?;
            }
            tag => anyhow::bail!("invalid Reply error option tag {tag}"),
        }
        match r.u8()? {
            0 => {}
            1 => {
                let _value = r.bytes()?;
            }
            tag => anyhow::bail!("invalid Reply value option tag {tag}"),
        }
        assert_eq!(r.remaining(), 0, "P-BB-21-12: trailing bytes in Reply");
        return Ok(seq);
    }
}

fn bku2_expect_close_after_ephemeral(socket: &Path, token: &str, kind: u8, topic: u8) {
    let mut stream = bku2_handshake(socket, token).expect("BKU2 handshake before close probe");
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("BKU2 close read timeout");
    let meta = bku2_meta_pair("ActorA", "state.v2");
    bku2_send_ephemeral(&mut stream, kind, topic, &meta, &[1, 2, 3])
        .expect("send BKU2 ephemeral");
    let mut buf = [0u8; 256];
    loop {
        match stream.read(&mut buf) {
            Ok(0) => return,
            Ok(_) => continue,
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::ConnectionReset | io::ErrorKind::BrokenPipe
                ) =>
            {
                return;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => {
                panic!("P-BB-21-12: daemon did not close after Ephemeral kind {kind}: {e}")
            }
        }
    }
}

fn copy_dir_files(src: &Path, dst: &Path) -> io::Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let target = dst.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_dir_files(&entry.path(), &target)?;
        } else {
            fs::copy(entry.path(), target)?;
        }
    }
    Ok(())
}

fn parse_error_body(body: &[u8]) -> anyhow::Result<(String, String, String)> {
    let mut r = Bku1Reader::new(body);
    let code = r.str()?;
    let message = r.str()?;
    let fix_hint = r.str()?;
    if r.remaining() != 0 {
        anyhow::bail!("trailing error-body bytes");
    }
    Ok((code, message, fix_hint))
}

fn session_info_body(session: &str, want_digest: bool, camera: Option<&str>) -> Vec<u8> {
    let mut w = Bku1Writer::new();
    w.str(session);
    w.bool(want_digest);
    w.opt_str(camera);
    w.finish()
}

struct RenderFrameSpec<'a> {
    session: &'a str,
    frame: i32,
    width: u32,
    height: u32,
    percentage: u32,
    samples: u32,
    engine: u8,
    device: u8,
    file_format: u8,
    film_transparent: bool,
    camera: Option<&'a str>,
    scene: Option<&'a str>,
    passes: &'a [&'a str],
    path: Option<&'a str>,
    use_cache: bool,
}

fn render_frame_payload(spec: &RenderFrameSpec<'_>) -> Vec<u8> {
    let mut w = Bku1Writer::new();
    w.str(spec.session);
    w.i32(spec.frame);
    w.u32(spec.width);
    w.u32(spec.height);
    w.u32(spec.percentage);
    w.u32(spec.samples);
    w.u8(spec.engine);
    w.u8(spec.device);
    w.u8(spec.file_format);
    w.bool(spec.film_transparent);
    w.opt_str(spec.camera);
    w.opt_str(spec.scene);
    w.u32(spec.passes.len() as u32);
    for pass in spec.passes {
        w.str(pass);
    }
    w.opt_str(spec.path);
    w.bool(spec.use_cache);
    w.finish()
}

fn program_run_payload(session: &str, mode: u8, program: &str, cwd: &Path) -> Vec<u8> {
    let cwd = cwd.to_str().expect("utf-8 cwd");
    let mut w = Bku1Writer::new();
    w.str(session);
    w.u8(mode);
    w.str(program);
    w.str(cwd);
    w.u32(0); // inputs
    w.u32(0); // args
    w.bool(false); // denoise
    w.bool(false); // include_qa
    w.finish()
}

// ---------------------------------------------------------------------------
// BKU1 / legacy reply parsing (independent wire model)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct SessionInfoReply {
    session_id: String,
    pid: u32,
    producer_generation: u64,
    scene: String,
    filepath: String,
    dirty: bool,
    sequence_digest: Option<String>,
}

fn parse_session_info(body: &[u8]) -> anyhow::Result<SessionInfoReply> {
    let mut r = Bku1Reader::new(body);
    let session_id = r.str()?;
    let pid = r.u32()?;
    let producer_generation = r.u64()?;
    let scene = r.str()?;
    let filepath = r.str()?;
    let dirty = r.bool()?;
    let sequence_digest = if r.bool()? { Some(r.str()?) } else { None };
    if r.remaining() != 0 {
        anyhow::bail!("trailing session-info bytes");
    }
    Ok(SessionInfoReply {
        session_id,
        pid,
        producer_generation,
        scene,
        filepath,
        dirty,
        sequence_digest,
    })
}

#[derive(Debug, Clone)]
struct RenderReceipt {
    path: String,
    frame: i32,
    width: u32,
    height: u32,
    file_format: u8,
    bytes: u64,
    producer_generation: u64,
    cached: bool,
}

fn parse_render_frame(body: &[u8]) -> anyhow::Result<RenderReceipt> {
    let mut r = Bku1Reader::new(body);
    let path = r.str()?;
    let frame = r.i32()?;
    let width = r.u32()?;
    let height = r.u32()?;
    let file_format = r.u8()?;
    let bytes = r.u64()?;
    let producer_generation = r.u64()?;
    let cached = r.bool()?;
    if r.remaining() != 0 {
        anyhow::bail!("trailing render-frame bytes");
    }
    Ok(RenderReceipt {
        path,
        frame,
        width,
        height,
        file_format,
        bytes,
        producer_generation,
        cached,
    })
}

#[derive(Debug, Clone)]
struct ProgramReceipt {
    cache_hit: bool,
    compile_ms: f64,
    dlopen_exec_ms: f64,
    sync_ms: f64,
    flush_ms: f64,
    worker_render_ms: f64,
    artifact_hash: String,
}

fn parse_program_run(body: &[u8]) -> anyhow::Result<ProgramReceipt> {
    let mut r = Bku1Reader::new(body);
    let cache_hit = r.bool()?;
    let compile_ms = r.f64()?;
    let dlopen_exec_ms = r.f64()?;
    let sync_ms = r.f64()?;
    let flush_ms = r.f64()?;
    let worker_render_ms = r.f64()?;
    let _worker_pid = r.u32()?;
    let artifact_hash = r.str()?;
    if r.remaining() != 0 {
        anyhow::bail!("trailing program-run bytes");
    }
    Ok(ProgramReceipt {
        cache_hit,
        compile_ms,
        dlopen_exec_ms,
        sync_ms,
        flush_ms,
        worker_render_ms,
        artifact_hash,
    })
}

#[derive(Debug, Clone)]
struct CameraInfo {
    name: String,
    lens_mm: f32,
    flags: u8,
}

#[derive(Debug, Clone)]
struct ObjectPatch {
    name: String,
    matrix: Option<[f32; 16]>,
    hash: Option<[u8; 32]>,
    color: Option<[f32; 4]>,
    visible: bool,
    polygons: Option<u32>,
}

#[derive(Debug, Clone)]
struct EntityRow {
    name: String,
    kind: u8,
}

#[derive(Debug, Clone)]
struct MeshBuf {
    hash: [u8; 32],
    raw: Vec<u8>,
}

#[derive(Debug, Clone)]
struct Delta {
    revision: u64,
    frame: i32,
    sections: u32,
    camera: Option<CameraInfo>,
    objects: Vec<ObjectPatch>,
    removed: Vec<String>,
    entities: Vec<EntityRow>,
    subscription: Option<u64>,
    meshes: Vec<MeshBuf>,
}

fn read_hash32(r: &mut Bku1Reader<'_>) -> anyhow::Result<[u8; 32]> {
    let bytes = r.take(32)?;
    let mut out = [0u8; 32];
    out.copy_from_slice(bytes);
    Ok(out)
}

fn read_f32x<const N: usize>(r: &mut Bku1Reader<'_>) -> anyhow::Result<[f32; N]> {
    let mut out = [0.0f32; N];
    for value in &mut out {
        *value = r.f32()?;
    }
    Ok(out)
}

fn sid_name(strings: &[String], sid: u32) -> anyhow::Result<String> {
    strings
        .get(sid as usize)
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("string id {sid} out of range"))
}

fn read_camera(r: &mut Bku1Reader<'_>, strings: &[String]) -> anyhow::Result<CameraInfo> {
    let name = sid_name(strings, r.u32()?)?;
    let _matrix = read_f32x::<16>(r)?;
    let lens_mm = r.f32()?;
    let _sensor_width = r.f32()?;
    let _ortho_scale = r.f32()?;
    let _clip_start = r.f32()?;
    let _clip_end = r.f32()?;
    let flags = r.u8()?;
    Ok(CameraInfo {
        name,
        lens_mm,
        flags,
    })
}

fn hex_of(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

fn validate_mesh(raw: &[u8], expected_hash: &[u8; 32]) -> anyhow::Result<(u32, u32)> {
    if raw.len() < 8 {
        anyhow::bail!("mesh payload shorter than 8 bytes");
    }
    let v = u32::from_le_bytes(raw[0..4].try_into().expect("v")) as usize;
    let t = u32::from_le_bytes(raw[4..8].try_into().expect("t")) as usize;
    let pos_end = 8 + 12 * v;
    let norm_end = pos_end + 12 * v;
    let idx_end = norm_end + 12 * t;
    let mask_end = idx_end + t;
    let raw_len = raw.len();
    if raw_len != mask_end {
        anyhow::bail!("mesh payload length {raw_len} != expected {mask_end} for V={v} T={t}");
    }
    for chunk in raw[8..pos_end].as_chunks::<4>().0 {
        if !f32::from_le_bytes(*chunk).is_finite() {
            anyhow::bail!("non-finite mesh position");
        }
    }
    for chunk in raw[pos_end..norm_end].as_chunks::<4>().0 {
        if !f32::from_le_bytes(*chunk).is_finite() {
            anyhow::bail!("non-finite mesh normal");
        }
    }
    for chunk in raw[norm_end..idx_end].as_chunks::<4>().0 {
        let idx = u32::from_le_bytes(*chunk) as usize;
        if idx >= v {
            anyhow::bail!("mesh index {idx} >= V={v}");
        }
    }
    let digest = blake3::hash(raw);
    if digest.as_bytes() != expected_hash {
        let got = digest.to_hex();
        let want = hex_of(expected_hash);
        anyhow::bail!("mesh hash {got} != {want}");
    }
    Ok((v as u32, t as u32))
}

fn decode_hash_hex(text: &str) -> anyhow::Result<[u8; 32]> {
    let text_len = text.len();
    if text_len != 64 {
        anyhow::bail!("hash length {text_len} != 64");
    }
    let mut out = [0u8; 32];
    for (i, pair) in text.as_bytes().as_chunks::<2>().0.iter().enumerate() {
        let pair = std::str::from_utf8(pair)?;
        out[i] = u8::from_str_radix(pair, 16)?;
    }
    Ok(out)
}

fn parse_delta(body: &[u8]) -> anyhow::Result<Delta> {
    let mut r = Bku1Reader::new(body);
    let revision = r.u64()?;
    let frame = r.i32()?;
    let _start = r.i32()?;
    let _end = r.i32()?;
    let _fps = r.f32()?;
    let has_camera = r.bool()?;
    let sections = r.u32()?;
    let strings_len = r.u32()? as usize;
    let mut strings = Vec::with_capacity(strings_len);
    for _ in 0..strings_len {
        strings.push(r.str()?);
    }
    let camera = if has_camera {
        Some(read_camera(&mut r, &strings)?)
    } else {
        None
    };
    let cameras_len = r.u32()? as usize;
    for _ in 0..cameras_len {
        let _ = read_camera(&mut r, &strings)?;
    }
    let objects_len = r.u32()? as usize;
    let mut objects = Vec::with_capacity(objects_len);
    for _ in 0..objects_len {
        let name = sid_name(&strings, r.u32()?)?;
        let flags = r.u8()?;
        if flags >= 32 {
            anyhow::bail!("invalid object flags {flags}");
        }
        let matrix = if flags & 1 != 0 {
            Some(read_f32x::<16>(&mut r)?)
        } else {
            None
        };
        let hash = if flags & 2 != 0 {
            Some(read_hash32(&mut r)?)
        } else {
            None
        };
        let color = if flags & 4 != 0 {
            Some(read_f32x::<4>(&mut r)?)
        } else {
            None
        };
        let visible = flags & 8 != 0;
        let polygons = if flags & 16 != 0 {
            Some(r.u32()?)
        } else {
            None
        };
        objects.push(ObjectPatch {
            name,
            matrix,
            hash,
            color,
            visible,
            polygons,
        });
    }
    let removed_len = r.u32()? as usize;
    let mut removed = Vec::with_capacity(removed_len);
    for _ in 0..removed_len {
        removed.push(sid_name(&strings, r.u32()?)?);
    }
    let mut entities = Vec::new();
    if sections & 1 != 0 {
        let count = r.u32()? as usize;
        for _ in 0..count {
            let name = sid_name(&strings, r.u32()?)?;
            let kind = r.u8()?;
            let _parent = r.u32()?;
            let collections = r.u32()? as usize;
            for _ in 0..collections {
                let _ = r.u32()?;
            }
            entities.push(EntityRow { name, kind });
        }
    }
    if sections & 128 != 0 {
        let _ = r.u32()?;
    }
    let subscription = if sections & 256 != 0 {
        Some(r.u64()?)
    } else {
        None
    };
    let meshes_len = r.u32()? as usize;
    let mut meshes = Vec::with_capacity(meshes_len);
    for _ in 0..meshes_len {
        let hash = read_hash32(&mut r)?;
        let len = r.u32()? as usize;
        let raw = r.take(len)?.to_vec();
        validate_mesh(&raw, &hash)?;
        meshes.push(MeshBuf { hash, raw });
    }
    let remaining = r.remaining();
    if remaining != 0 {
        anyhow::bail!("trailing scene-delta bytes: {remaining}");
    }
    Ok(Delta {
        revision,
        frame,
        sections,
        camera,
        objects,
        removed,
        entities,
        subscription,
        meshes,
    })
}

fn legacy_watch_request(
    socket: &Path,
    token: &str,
    cmd: &str,
    params: Value,
) -> anyhow::Result<(Value, Vec<Vec<u8>>)> {
    let mut stream = raw_unix(socket);
    let req = json!({"protocol": 6, "token": token, "cmd": cmd, "params": params});
    write_frame(&mut stream, &req)?;
    stream.flush()?;
    let header = read_frame(&mut stream)?
        .ok_or_else(|| anyhow::anyhow!("legacy watch closed without a header"))?;
    let mut buffers = Vec::new();
    if let Some(meshes) = header.get("meshes").and_then(Value::as_array) {
        for mesh in meshes {
            let n = mesh["bytes"].as_u64().unwrap_or(0) as usize;
            let mut buf = vec![0u8; n];
            stream.read_exact(&mut buf)?;
            buffers.push(buf);
        }
    } else if let Some(n) = header.get("png_bytes").and_then(Value::as_u64) {
        let mut buf = vec![0u8; n as usize];
        stream.read_exact(&mut buf)?;
        buffers.push(buf);
    }
    Ok((header, buffers))
}

// ---------------------------------------------------------------------------
// P-BB-21-1: MCP legacy framing, JSON-RPC 2.0 errors, compact catalog
// ---------------------------------------------------------------------------

/// P-BB-21-1: real `ba mcp` stdio framing: pre-init probe, legacy initialize,
/// compact 4-tool schema contract, notifications without replies, malformed JSON
/// and ids, unknown method/tool, overlong line, `--no-output-schema`, `--edit`
/// validation and clean stdin-EOF exit 0.
#[test]
fn p_bb_21_1_mcp_legacy_framing_and_jsonrpc_errors() {
    let sb = Sandbox::new("t21-mcp-frame").expect("sandbox");
    let mut c = start_mcp(&sb, &["--session", "mf"], &[("BAKU_MCP_AUTOSTART", "0")]);

    // Before initialize, ping and tools/list are legal legacy probes.
    let ping = c.request("ping", json!({})).expect("pre-init ping");
    assert!(
        ping["result"].is_object(),
        "P-BB-21-1: ping result must be an object: {ping}"
    );

    let list = c
        .request("tools/list", json!({}))
        .expect("pre-init tools/list");
    let result = &list["result"];
    let tools = result["tools"].as_array().expect("tools array");
    let names: Vec<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
    assert_eq!(
        names,
        vec!["ba_run", "ba_call", "ba_guide", "ba_status"],
        "P-BB-21-1: compact catalog must be exactly 4 tools"
    );
    let serialized = serde_json::to_vec(result).expect("serialize tools/list");
    let serialized_len = serialized.len();
    assert!(
        serialized_len <= 2560,
        "P-BB-21-1: compact tools/list must stay <=2560 bytes, got {serialized_len}"
    );
    let expected_props: BTreeMap<&str, &[&str]> = BTreeMap::from([
        (
            "ba_run",
            &[
                "code",
                "path",
                "blood",
                "in",
                "session",
                "root",
                "params",
                "save_script",
                "render",
                "preview",
                "views",
                "size",
                "spp",
                "device",
                "denoise",
                "out",
                "save",
                "frames",
                "out_dir",
                "frame_size",
                "frame_spp",
                "attach",
                "qa",
            ][..],
        ),
        (
            "ba_call",
            &["command", "params", "args", "session", "root", "attach"][..],
        ),
        ("ba_guide", &["topic", "search", "describe", "full"][..]),
        (
            "ba_status",
            &["action", "session", "job_id", "path", "root", "timeout_ms"][..],
        ),
    ]);
    for tool in tools {
        let name = tool["name"].as_str().expect("tool name");
        assert_eq!(tool["inputSchema"]["type"], "object", "P-BB-21-1: {name}");
        let props: BTreeSet<&str> = tool["inputSchema"]["properties"]
            .as_object()
            .unwrap_or_else(|| panic!("P-BB-21-1: {name} properties"))
            .keys()
            .map(String::as_str)
            .collect();
        let expected: BTreeSet<&str> = expected_props[name].iter().copied().collect();
        assert_eq!(props, expected, "P-BB-21-1: {name} inputSchema properties");
        assert!(
            tool.get("outputSchema").is_none(),
            "P-BB-21-1: compact {name} must not carry outputSchema"
        );
    }
    let by_name: BTreeMap<&str, &Value> = tools
        .iter()
        .map(|t| (t["name"].as_str().unwrap_or(""), t))
        .collect();
    assert_eq!(
        by_name["ba_call"]["inputSchema"]["required"],
        json!(["command"]),
        "P-BB-21-1: ba_call requires command"
    );
    assert_eq!(
        by_name["ba_run"]["inputSchema"]["properties"]["views"]["enum"],
        json!(["four_angles", "orbit", "ortho3"]),
        "P-BB-21-1: ba_run views enum"
    );
    assert_eq!(
        by_name["ba_run"]["inputSchema"]["properties"]["device"]["enum"],
        json!(["GPU", "CPU", "AUTO"]),
        "P-BB-21-1: ba_run device enum"
    );
    assert_eq!(
        by_name["ba_status"]["inputSchema"]["properties"]["action"]["enum"],
        json!([
            "status", "sessions", "gpu", "jobs", "wait", "cancel", "image", "ls", "read"
        ]),
        "P-BB-21-1: ba_status action enum"
    );

    // tools/call before initialize is refused with -32602.
    let pre_call = c
        .request(
            "tools/call",
            json!({"name": "ba_guide", "arguments": {"topic": "list"}}),
        )
        .expect("pre-init tools/call");
    assert_eq!(
        pre_call["error"]["code"],
        json!(-32602),
        "P-BB-21-1: tools/call before initialize must be -32602: {pre_call}"
    );

    // Legacy initialize negotiates the requested supported version.
    let init = c
        .request(
            "initialize",
            json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "t21", "version": "1.0"}
            }),
        )
        .expect("initialize");
    let init_res = &init["result"];
    assert_eq!(
        init_res["protocolVersion"],
        json!("2024-11-05"),
        "P-BB-21-1: legacy initialize echo: {init_res}"
    );
    assert_eq!(
        init_res["capabilities"]["tools"]["listChanged"],
        json!(false),
        "P-BB-21-1: capabilities"
    );
    assert_eq!(init_res["serverInfo"]["name"], json!("baku"));
    assert!(
        init_res["serverInfo"]["version"]
            .as_str()
            .is_some_and(|v| !v.is_empty()),
        "P-BB-21-1: server version"
    );
    assert_eq!(
        init_res["instructions"],
        json!(COMPACT_INSTRUCTIONS),
        "P-BB-21-1: compact instructions must match exactly"
    );

    // notifications/initialized must not produce a reply line.
    c.notify("notifications/initialized", json!({}))
        .expect("notify initialized");
    c.send_raw_line(&json!({"jsonrpc": "2.0", "id": 777, "method": "ping"}).to_string())
        .expect("raw ping");
    let first_line = c.recv_json().expect("ping reply");
    assert_eq!(
        first_line["id"],
        json!(777),
        "P-BB-21-1: a notification must not produce a response: {first_line}"
    );

    // Blank lines and CRLF are accepted; string ids are echoed.
    c.send_raw_line("").expect("blank line");
    c.send_raw_line("   ").expect("whitespace line");
    c.send_raw_line("{\"jsonrpc\":\"2.0\",\"id\":\"str-id\",\"method\":\"ping\"}\r")
        .expect("crlf ping");
    let crlf = c.recv_json().expect("crlf reply");
    assert_eq!(crlf["id"], json!("str-id"), "P-BB-21-1: string id: {crlf}");

    // Malformed JSON and invalid ids.
    c.send_raw_line("{not json").expect("bad json");
    let bad_json = c.recv_json().expect("parse error");
    assert_eq!(
        bad_json["error"]["code"],
        json!(-32700),
        "P-BB-21-1: malformed JSON: {bad_json}"
    );
    assert!(bad_json["id"].is_null(), "P-BB-21-1: parse error id null");

    for (line, label) in [
        (r#"{"jsonrpc":"2.0","id":null,"method":"ping"}"#, "null id"),
        (r#"{"jsonrpc":"2.0","id":[1],"method":"ping"}"#, "array id"),
        (
            r#"{"jsonrpc":"2.0","id":{"a":1},"method":"ping"}"#,
            "object id",
        ),
    ] {
        c.send_raw_line(line).expect("invalid id line");
        let resp = c.recv_json().expect("invalid id reply");
        assert_eq!(
            resp["error"]["code"],
            json!(-32600),
            "P-BB-21-1: {label} must be -32600: {resp}"
        );
        assert!(resp["id"].is_null(), "P-BB-21-1: {label} id null");
    }

    // Unknown method and malformed tools/call params.
    let unknown = c
        .request("no/such/method", json!({}))
        .expect("unknown method");
    assert_eq!(
        unknown["error"]["code"],
        json!(-32601),
        "P-BB-21-1: unknown method: {unknown}"
    );
    for params in [
        json!({}),
        json!({"name": "", "arguments": {}}),
        json!({"name": "ba_guide", "arguments": []}),
        json!({"name": "x", "arguments": {}}),
    ] {
        let resp = c.request("tools/call", params.clone()).expect("bad params");
        assert_eq!(
            resp["error"]["code"],
            json!(-32602),
            "P-BB-21-1: malformed tools/call {params}: {resp}"
        );
    }
    let unknown_tool = c
        .request(
            "tools/call",
            json!({"name": "definitely_not_a_tool", "arguments": {}}),
        )
        .expect("unknown tool");
    assert_eq!(
        unknown_tool["error"]["code"],
        json!(-32602),
        "P-BB-21-1: unknown tool: {unknown_tool}"
    );
    assert_eq!(
        unknown_tool["error"]["data"]["code"],
        json!("UNKNOWN_COMMAND"),
        "P-BB-21-1: unknown tool carries structured data: {unknown_tool}"
    );

    // Compact tool success shape and tool-level error shape.
    let guide = mcp_tool_raw(&mut c, "ba_guide", json!({"topic": "list"}));
    assert_eq!(guide["isError"], json!(false), "P-BB-21-1: {guide}");
    assert!(
        !compact_text(&guide).trim().is_empty(),
        "P-BB-21-1: ba_guide topic list must produce output"
    );
    assert!(
        guide.get("structuredContent").is_none(),
        "P-BB-21-1: compact result has no structuredContent: {guide}"
    );
    let bad_topic = mcp_tool_raw(&mut c, "ba_guide", json!({"topic": "no-such-topic-xyz"}));
    assert_eq!(bad_topic["isError"], json!(true));
    assert_eq!(
        compact_err_code(&bad_topic),
        "UNKNOWN_TOPIC",
        "P-BB-21-1: unknown guide topic: {bad_topic}"
    );

    // Overlong line (>32 MiB) becomes a parse error and the connection survives.
    let overlong = "x".repeat(32 * 1024 * 1024 + 1);
    c.send_raw_line(&overlong).expect("oversize line");
    let over = c.recv_json().expect("overlong reply");
    assert_eq!(
        over["error"]["code"],
        json!(-32700),
        "P-BB-21-1: overlong frame: {over}"
    );
    assert!(over["id"].is_null(), "P-BB-21-1: overlong id null");
    let after = c.request("ping", json!({})).expect("ping after overlong");
    assert!(after["result"].is_object(), "P-BB-21-1: {after}");

    let exit = c.close(Duration::from_secs(15)).expect("close mcp");
    assert_eq!(exit, Some(0), "P-BB-21-1: clean stdin EOF exit code");

    // --no-output-schema keeps the compact catalog identical.
    let mut no_schema = start_mcp(&sb, &["--no-output-schema"], &[("BAKU_MCP_AUTOSTART", "0")]);
    no_schema.initialize().expect("initialize no-schema");
    let list = no_schema
        .request("tools/list", json!({}))
        .expect("tools/list no-schema");
    let tools = list["result"]["tools"].as_array().expect("tools");
    assert_eq!(
        tools.len(),
        4,
        "P-BB-21-1: --no-output-schema keeps 4 tools"
    );
    for tool in tools {
        assert!(
            tool.get("outputSchema").is_none(),
            "P-BB-21-1: --no-output-schema omits outputSchema: {tool}"
        );
    }
    let exit = no_schema.close(Duration::from_secs(15)).expect("close");
    assert_eq!(exit, Some(0), "P-BB-21-1: no-schema exit");

    // --edit validates its path before serving; a valid dir lists edit with outputSchema.
    let missing = sb.path("no-such-project-dir");
    let missing_s = missing.to_string_lossy().into_owned();
    let out = sb
        .ba(&["mcp", "--edit", missing_s.as_str()])
        .expect("ba mcp --edit missing");
    let out_summary = out.summary();
    assert_eq!(
        out.code,
        Some(2),
        "P-BB-21-1: missing --edit must exit 2: {out_summary}"
    );
    assert_eq!(
        out.err_code().as_deref(),
        Some("VALIDATION_ERROR"),
        "P-BB-21-1: missing --edit error: {out_summary}"
    );
    let parse = sb
        .ba(&["mcp", "--edit"])
        .expect("ba mcp --edit missing value");
    assert_eq!(parse.code, Some(2), "P-BB-21-1: --edit without value");
    let parse_summary = parse.summary();
    assert_eq!(
        parse.err_code().as_deref(),
        Some("PARSE_ERROR"),
        "P-BB-21-1: --edit parse error: {parse_summary}"
    );

    let project = sb.path("proj");
    fs::create_dir_all(&project).expect("project dir");
    let project_s = project.to_string_lossy().into_owned();
    let mut edit = start_mcp(
        &sb,
        &["--edit", project_s.as_str()],
        &[("BAKU_MCP_AUTOSTART", "0")],
    );
    edit.initialize().expect("initialize edit");
    let list = edit
        .request("tools/list", json!({}))
        .expect("tools/list edit");
    let tools = list["result"]["tools"].as_array().expect("tools");
    let names: Vec<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
    assert_eq!(
        names,
        vec!["ba_run", "ba_call", "ba_guide", "ba_status", "edit"],
        "P-BB-21-1: compact catalog with --edit lists edit as the 5th tool"
    );
    let edit_tool = tools
        .iter()
        .find(|t| t["name"] == "edit")
        .expect("P-BB-21-1: edit tool listed");
    assert!(
        edit_tool.get("outputSchema").is_some(),
        "P-BB-21-1: edit must expose outputSchema by default: {edit_tool}"
    );
    let exit = edit.close(Duration::from_secs(15)).expect("close edit");
    assert_eq!(exit, Some(0), "P-BB-21-1: edit client exit");

    // --edit combined with --no-output-schema lists all 5 tools without outputSchema.
    let mut edit_no_schema = start_mcp(
        &sb,
        &["--edit", project_s.as_str(), "--no-output-schema"],
        &[("BAKU_MCP_AUTOSTART", "0")],
    );
    edit_no_schema
        .initialize()
        .expect("initialize edit no-schema");
    let list = edit_no_schema
        .request("tools/list", json!({}))
        .expect("tools/list edit no-schema");
    let tools = list["result"]["tools"].as_array().expect("tools");
    let names: Vec<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
    assert_eq!(
        names,
        vec!["ba_run", "ba_call", "ba_guide", "ba_status", "edit"],
        "P-BB-21-1: --edit --no-output-schema still lists all 5 tools"
    );
    for tool in tools {
        assert!(
            tool.get("outputSchema").is_none(),
            "P-BB-21-1: --edit --no-output-schema omits outputSchema on every tool: {tool}"
        );
    }
    let exit = edit_no_schema
        .close(Duration::from_secs(15))
        .expect("close edit no-schema");
    assert_eq!(exit, Some(0), "P-BB-21-1: edit no-schema client exit");
}

// ---------------------------------------------------------------------------
// P-BB-21-11: compact edit/tasks catalog and ba_status wait deadlines
// ---------------------------------------------------------------------------

/// P-BB-21-11: BAKU_TASKS=true lists the 4 task tools with the compact catalog,
/// --edit adds the 9th tool, ba_status advertises timeout_ms minimum 0, and
/// ba_status wait against a real background daemon.selftest job handles 0/short/
/// long timeouts, rejects negative deadlines, and succeeds for any bounded wait.
#[test]
fn p_bb_21_11_mcp_compact_edit_tasks_list_and_status_wait() {
    let sb = Sandbox::new("t21-mcp-tasks").expect("sandbox");

    let mut tasks = start_mcp(
        &sb,
        &[],
        &[("BAKU_MCP_AUTOSTART", "0"), ("BAKU_TASKS", "true")],
    );
    tasks.initialize().expect("initialize tasks");
    let list = tasks
        .request("tools/list", json!({}))
        .expect("tools/list tasks");
    let tools = list["result"]["tools"].as_array().expect("tools");
    let names: Vec<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
    assert_eq!(
        names,
        vec![
            "ba_run", "ba_call", "ba_guide", "ba_status", "task", "put", "wait", "status"
        ],
        "P-BB-21-11: BAKU_TASKS=true must list 8 distinct tools"
    );
    assert_eq!(
        names.iter().copied().collect::<BTreeSet<_>>().len(),
        names.len(),
        "P-BB-21-11: compact and task tool names must not duplicate: {names:?}"
    );
    let status = mcp_tool_raw(&mut tasks, "status", json!({}));
    assert_ne!(
        status["isError"].as_bool(),
        Some(true),
        "P-BB-21-11: task status tool must succeed, not UNKNOWN_COMMAND: {status}"
    );
    let ba_status = tools
        .iter()
        .find(|t| t["name"] == "ba_status")
        .expect("P-BB-21-11: ba_status listed");
    assert_eq!(
        ba_status["inputSchema"]["properties"]["timeout_ms"]["minimum"],
        json!(0),
        "P-BB-21-11: ba_status timeout_ms minimum schema"
    );
    let exit = tasks.close(Duration::from_secs(15)).expect("close tasks mcp");
    assert_eq!(exit, Some(0), "P-BB-21-11: tasks mcp exit");

    let project = sb.path("proj");
    fs::create_dir_all(&project).expect("project dir");
    let project_s = project.to_string_lossy().into_owned();
    let mut edit = start_mcp(
        &sb,
        &["--edit", project_s.as_str()],
        &[("BAKU_MCP_AUTOSTART", "0"), ("BAKU_TASKS", "true")],
    );
    edit.initialize().expect("initialize edit+tasks");
    let list = edit
        .request("tools/list", json!({}))
        .expect("tools/list edit+tasks");
    let names: Vec<&str> = list["result"]["tools"]
        .as_array()
        .expect("tools")
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    assert_eq!(
        names,
        vec![
            "ba_run", "ba_call", "ba_guide", "ba_status", "task", "put", "wait", "status", "edit"
        ],
        "P-BB-21-11: --edit with BAKU_TASKS=true must list all 9 tools"
    );
    let exit = edit.close(Duration::from_secs(15)).expect("close edit mcp");
    assert_eq!(exit, Some(0), "P-BB-21-11: edit mcp exit");

    let mut daemon =
        Daemon::start_in(&sb, DaemonOpts::supervised("wait")).expect("wait daemon");
    let mut client = daemon.client().expect("daemon client");
    let submitted = client
        .call(
            "daemon.selftest",
            json!({"background": true, "steps": 6, "step_ms": 120}),
        )
        .unwrap_or_else(|e| panic!("P-BB-21-11: submit daemon.selftest: {e}"))
        .expect_ok("P-BB-21-11")
        .unwrap_or_else(|e| panic!("P-BB-21-11: background submit result: {e}"));
    let jid = submitted["job_id"]
        .as_str()
        .expect("P-BB-21-11: background job_id")
        .to_owned();
    drop(client);

    let mut c = start_mcp(
        &sb,
        &["--session", "wait"],
        &[("BAKU_MCP_AUTOSTART", "0")],
    );
    c.initialize().expect("initialize wait mcp");
    for timeout_ms in [0u64, 20] {
        let res = mcp_tool_raw(
            &mut c,
            "ba_status",
            json!({
                "action": "wait",
                "session": "wait",
                "job_id": jid.as_str(),
                "timeout_ms": timeout_ms
            }),
        );
        assert_ne!(
            res["isError"].as_bool(),
            Some(true),
            "P-BB-21-11: ba_status wait timeout_ms={timeout_ms} errored: {res}"
        );
        let parsed = compact_json(&res);
        assert_eq!(
            parsed["job_id"].as_str(),
            Some(jid.as_str()),
            "P-BB-21-11: timeout_ms={timeout_ms} job_id: {parsed}"
        );
        assert!(
            parsed["timed_out"].is_boolean(),
            "P-BB-21-11: timeout_ms={timeout_ms} must return boolean timed_out: {parsed}"
        );
    }

    let done = mcp_tool_raw(
        &mut c,
        "ba_status",
        json!({
            "action": "wait",
            "session": "wait",
            "job_id": jid.as_str(),
            "timeout_ms": 15_000
        }),
    );
    assert_ne!(
        done["isError"].as_bool(),
        Some(true),
        "P-BB-21-11: long ba_status wait errored: {done}"
    );
    let parsed = compact_json(&done);
    assert_eq!(
        parsed["job_id"].as_str(),
        Some(jid.as_str()),
        "P-BB-21-11: long wait job_id: {parsed}"
    );
    assert_eq!(
        parsed["state"].as_str(),
        Some("succeeded"),
        "P-BB-21-11: long wait must finish the job: {parsed}"
    );
    assert_eq!(
        parsed["timed_out"].as_bool(),
        Some(false),
        "P-BB-21-11: long wait must not time out: {parsed}"
    );

    let bad = mcp_tool_raw(
        &mut c,
        "ba_status",
        json!({
            "action": "wait",
            "session": "wait",
            "job_id": jid.as_str(),
            "timeout_ms": -1
        }),
    );
    assert_eq!(
        bad["isError"].as_bool(),
        Some(true),
        "P-BB-21-11: negative timeout_ms must be rejected: {bad}"
    );
    assert_eq!(
        compact_err_code(&bad),
        "VALIDATION_ERROR",
        "P-BB-21-11: negative timeout_ms error code: {bad}"
    );

    bb_property(
        "P-BB-21-11",
        6,
        gens::u32_range(0..=500),
        |_cx, ms| {
            let timeout_ms = u64::from(ms);
            let res = mcp_tool_raw(
                &mut c,
                "ba_status",
                json!({
                    "action": "wait",
                    "session": "wait",
                    "job_id": jid.as_str(),
                    "timeout_ms": timeout_ms
                }),
            );
            prop_assert_eq!(
                res["isError"].as_bool(),
                Some(false),
                "P-BB-21-11: timeout_ms {timeout_ms} errored: {res}"
            );
            let parsed = compact_json(&res);
            prop_assert_eq!(
                parsed["job_id"].as_str(),
                Some(jid.as_str()),
                "job_id"
            );
            prop_assert_eq!(
                parsed["timed_out"].as_bool(),
                Some(false),
                "timeout_ms {timeout_ms}: {parsed}"
            );
            prop_assert_eq!(
                parsed["state"].as_str(),
                Some("succeeded"),
                "timeout_ms {timeout_ms}: {parsed}"
            );
        },
    )
    .check();

    let exit = c.close(Duration::from_secs(15)).expect("close wait mcp");
    assert_eq!(exit, Some(0), "P-BB-21-11: wait mcp exit");
    daemon
        .finish()
        .expect("P-BB-21-11 M-ALL-3 daemon finish");
}

// ---------------------------------------------------------------------------
// P-BB-21-2: MCP modern/stateless era
// ---------------------------------------------------------------------------

/// P-BB-21-2: modern stateless MCP metadata validation, `server/discover`,
/// unsupported protocol version -32022 with supported list, batch rejection with
/// no side effects, notifications without replies, and legacy/modern era isolation.
#[test]
fn p_bb_21_2_mcp_modern_stateless_era() {
    let sb = Sandbox::new("t21-mcp-modern").expect("sandbox");
    let mut c = start_mcp(&sb, &["--session", "mod"], &[("BAKU_MCP_AUTOSTART", "0")]);

    let discover = modern_request(&mut c, "server/discover", json!({}));
    let result = &discover["result"];
    assert_eq!(
        result["supportedVersions"],
        json!([
            "2026-07-28",
            "2025-11-25",
            "2025-06-18",
            "2025-03-26",
            "2024-11-05"
        ]),
        "P-BB-21-2: supported versions: {result}"
    );
    assert_eq!(result["capabilities"], json!({"tools": {}}));
    assert_eq!(
        result["_meta"]["io.modelcontextprotocol/serverInfo"]["name"],
        json!("baku")
    );
    assert_eq!(
        result["instructions"],
        json!(COMPACT_INSTRUCTIONS),
        "P-BB-21-2: discover instructions"
    );
    assert_eq!(result["resultType"], json!("complete"));
    assert_eq!(result["ttlMs"], json!(0));
    assert_eq!(result["cacheScope"], json!("private"));

    let list = modern_request(&mut c, "tools/list", json!({}));
    let lr = &list["result"];
    assert_eq!(lr["tools"].as_array().map(Vec::len), Some(4));
    assert_eq!(lr["resultType"], json!("complete"));
    assert_eq!(lr["ttlMs"], json!(0));
    assert_eq!(lr["cacheScope"], json!("private"));

    // Unsupported stateless protocol version -> -32022 with structured data.
    let unsupported = c
        .request(
            "tools/list",
            json!({"_meta": meta_with("2099-01-01", true)}),
        )
        .expect("unsupported version");
    assert_eq!(
        unsupported["error"]["code"],
        json!(-32022),
        "P-BB-21-2: unsupported version: {unsupported}"
    );
    assert_eq!(
        unsupported["error"]["data"]["requested"],
        json!("2099-01-01")
    );
    assert_eq!(
        unsupported["error"]["data"]["supported"],
        json!([
            "2026-07-28",
            "2025-11-25",
            "2025-06-18",
            "2025-03-26",
            "2024-11-05"
        ])
    );

    // Missing metadata on a modern connection -> -32602.
    let no_meta = c.request("ping", json!({})).expect("missing meta");
    assert_eq!(
        no_meta["error"]["code"],
        json!(-32602),
        "P-BB-21-2: missing _meta: {no_meta}"
    );
    let no_caps = c
        .request(
            "tools/list",
            json!({"_meta": meta_with("2026-07-28", false)}),
        )
        .expect("missing capabilities");
    assert_eq!(
        no_caps["error"]["code"],
        json!(-32602),
        "P-BB-21-2: missing clientCapabilities: {no_caps}"
    );
    let bad_info = c
        .request(
            "ping",
            json!({"_meta": {
                "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                "io.modelcontextprotocol/clientCapabilities": {},
                "io.modelcontextprotocol/clientInfo": {"name": 7, "version": "1"}
            }}),
        )
        .expect("bad clientInfo");
    assert_eq!(
        bad_info["error"]["code"],
        json!(-32602),
        "P-BB-21-2: malformed clientInfo: {bad_info}"
    );
    let mut bad_token_meta = modern_meta();
    bad_token_meta["progressToken"] = json!({"bad": true});
    let bad_token = c
        .request("ping", json!({"_meta": bad_token_meta}))
        .expect("bad progressToken");
    assert_eq!(
        bad_token["error"]["code"],
        json!(-32602),
        "P-BB-21-2: invalid progressToken: {bad_token}"
    );

    // Modern compact tool call succeeds and carries resultType.
    let call = modern_request(
        &mut c,
        "tools/call",
        json!({"name": "ba_guide", "arguments": {"topic": "list"}}),
    );
    assert!(call.get("error").is_none(), "P-BB-21-2: {call}");
    assert_eq!(call["result"]["resultType"], json!("complete"));
    assert_eq!(call["result"]["isError"], json!(false));

    // Notification produces no reply line.
    let notify = json!({
        "jsonrpc": "2.0",
        "method": "notifications/initialized",
        "params": {"_meta": modern_meta()}
    });
    c.send_raw_line(&notify.to_string()).expect("notify");
    c.send_raw_line(
        &json!({
            "jsonrpc": "2.0",
            "id": 888,
            "method": "ping",
            "params": {"_meta": modern_meta()}
        })
        .to_string(),
    )
    .expect("modern ping");
    let ping = c.recv_json().expect("modern ping reply");
    assert_eq!(ping["id"], json!(888), "P-BB-21-2: {ping}");

    // Modern batches are rejected as a whole and have no side effects.
    let batch = json!([
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "session_reset",
                "arguments": {"session": "batchno", "width": 320},
                "_meta": modern_meta()
            }
        },
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "ping",
            "params": {"_meta": modern_meta()}
        }
    ]);
    c.send_raw_line(&batch.to_string()).expect("batch");
    let batch_resp = c.recv_json().expect("batch reply");
    assert_eq!(
        batch_resp["error"]["code"],
        json!(-32600),
        "P-BB-21-2: modern batch: {batch_resp}"
    );
    assert!(batch_resp["id"].is_null());
    assert!(
        !session_record_path(&sb.runtime_dir, "batchno").exists(),
        "P-BB-21-2: rejected batch must not create a session record"
    );
    assert!(
        !life_lock_path(&sb.runtime_dir, "batchno").exists(),
        "P-BB-21-2: rejected batch must not create a life lock"
    );

    // initialize is refused after modern era selection.
    let init = c
        .request(
            "initialize",
            json!({"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}),
        )
        .expect("initialize after modern");
    assert_eq!(
        init["error"]["code"],
        json!(-32600),
        "P-BB-21-2: initialize after modern: {init}"
    );
    let exit = c.close(Duration::from_secs(15)).expect("close modern");
    assert_eq!(exit, Some(0));

    // Legacy era: unknown initialize version falls back to 2025-11-25, and a later
    // modern request is refused because eras never mix.
    let mut legacy = start_mcp(&sb, &[], &[("BAKU_MCP_AUTOSTART", "0")]);
    let init = legacy
        .request(
            "initialize",
            json!({"protocolVersion": "weird-version", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}),
        )
        .expect("legacy initialize");
    assert_eq!(
        init["result"]["protocolVersion"],
        json!("2025-11-25"),
        "P-BB-21-2: unknown legacy version falls back: {init}"
    );
    let mix = legacy
        .request("ping", json!({"_meta": modern_meta()}))
        .expect("modern after legacy");
    assert_eq!(
        mix["error"]["code"],
        json!(-32600),
        "P-BB-21-2: modern request after legacy init: {mix}"
    );
    let mix_call = legacy
        .request(
            "tools/call",
            json!({
                "name": "ba_guide",
                "arguments": {"topic": "list"},
                "_meta": modern_meta()
            }),
        )
        .expect("modern call after legacy");
    assert_eq!(
        mix_call["error"]["code"],
        json!(-32600),
        "P-BB-21-2: mixed era tool call: {mix_call}"
    );
    let exit = legacy.close(Duration::from_secs(15)).expect("close legacy");
    assert_eq!(exit, Some(0));

    // A fresh legacy connection echoes a supported initialize version.
    let mut legacy2 = start_mcp(&sb, &[], &[("BAKU_MCP_AUTOSTART", "0")]);
    let init = legacy2
        .request(
            "initialize",
            json!({"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}),
        )
        .expect("legacy initialize 2025-06-18");
    assert_eq!(init["result"]["protocolVersion"], json!("2025-06-18"));
    let exit = legacy2
        .close(Duration::from_secs(15))
        .expect("close legacy2");
    assert_eq!(exit, Some(0));
}

// ---------------------------------------------------------------------------
// P-BB-21-3: compact tools run real Blood, inspect, render and report errors
// ---------------------------------------------------------------------------

/// P-BB-21-3: `ba_run` executes real Blood (cache_hit on repeat, save_script),
/// `ba_call scene.inspect` observes the scene, `ba_call render.frame` workbench
/// attaches a valid PNG block, and compile/validation errors set isError with JSON.
#[test]
fn p_bb_21_3_mcp_compact_blood_scene_and_workbench() {
    let sb = Sandbox::new("t21-mcp-run").expect("sandbox");
    let root_s = sb.work_dir.to_string_lossy().into_owned();
    let mut c = start_mcp(&sb, &["--session", "mcprun"], &[]);
    c.initialize().expect("initialize");

    let run_args = json!({"session": "mcprun", "code": SCENE_SCRIPT});
    let res1 = mcp_tool_raw(&mut c, "ba_run", run_args.clone());
    assert_eq!(res1["isError"], json!(false), "P-BB-21-3: {res1}");
    let out1 = compact_json(&res1);
    assert_eq!(out1["ok"], json!(true), "P-BB-21-3: {out1}");
    assert_eq!(out1["schema"], json!("baku.run/1"), "P-BB-21-3: {out1}");
    assert_eq!(out1["session"], json!("mcprun"));
    assert_eq!(
        out1["blood"]["cache_hit"],
        json!(false),
        "P-BB-21-3: first compile is a cache miss: {out1}"
    );
    let artifact = out1["blood"]["artifact_hash"]
        .as_str()
        .expect("artifact_hash");
    assert!(!artifact.is_empty(), "P-BB-21-3: artifact hash: {out1}");

    let rst = mcp_tool_raw(
        &mut c,
        "ba_call",
        json!({"session": "mcprun", "command": "session.reset", "params": {}}),
    );
    assert_eq!(rst["isError"], json!(false), "P-BB-21-3 reset: {rst}");
    let res2 = mcp_tool_raw(&mut c, "ba_run", run_args);
    assert_eq!(res2["isError"], json!(false), "P-BB-21-3: {res2}");
    let out2 = compact_json(&res2);
    assert_eq!(
        out2["blood"]["cache_hit"],
        json!(true),
        "P-BB-21-3: second identical run hits cache: {out2}"
    );
    assert_eq!(out2["blood"]["artifact_hash"], json!(artifact));

    // scene.inspect sees the real Crate mesh created by Blood.
    let inspect = mcp_tool_raw(
        &mut c,
        "ba_call",
        json!({
            "session": "mcprun",
            "command": "scene.inspect",
            "params": {"type_filter": ["MESH"], "limit": 10}
        }),
    );
    assert_eq!(inspect["isError"], json!(false), "P-BB-21-3: {inspect}");
    let inspected = compact_json(&inspect);
    assert_eq!(
        inspected["objects_total"],
        json!(3),
        "P-BB-21-3: {inspected}"
    );
    let objects = inspected["objects"].as_array().expect("objects");
    assert_eq!(objects.len(), 1, "P-BB-21-3: {inspected}");
    assert_eq!(objects[0]["name"], json!("Crate"), "P-BB-21-3: {objects:?}");

    // save_script writes the exact source under root before running.
    let save_args = json!({
        "session": "mcprun",
        "code": SCENE_SCRIPT,
        "save_script": "saved.blood",
        "root": root_s
    });
    let rst2 = mcp_tool_raw(
        &mut c,
        "ba_call",
        json!({"session": "mcprun", "command": "session.reset", "params": {}}),
    );
    assert_eq!(rst2["isError"], json!(false), "P-BB-21-3 reset2: {rst2}");
    let saved_res = mcp_tool_raw(&mut c, "ba_run", save_args);
    assert_eq!(saved_res["isError"], json!(false), "P-BB-21-3: {saved_res}");
    let saved_path = sb.path("saved.blood");
    assert_eq!(
        fs::read_to_string(&saved_path).expect("saved.blood"),
        SCENE_SCRIPT,
        "P-BB-21-3: save_script content"
    );

    // Workbench render through ba_call attaches a real PNG image block.
    let png = sb.path("render.png");
    let png_s = png.to_string_lossy().into_owned();
    let render = mcp_tool_raw(
        &mut c,
        "ba_call",
        json!({
            "session": "mcprun",
            "command": "render.frame",
            "params": {"preset": "workbench", "width": 32, "height": 24, "path": png_s}
        }),
    );
    assert_eq!(render["isError"], json!(false), "P-BB-21-3: {render}");
    let rendered = compact_json(&render);
    assert_eq!(rendered["width"], json!(32), "P-BB-21-3: {rendered}");
    assert_eq!(rendered["height"], json!(24));
    let returned_path = PathBuf::from(rendered["path"].as_str().expect("render path"));
    assert_eq!(
        fs::canonicalize(returned_path).expect("canonical render path"),
        fs::canonicalize(&png).expect("canonical expected png"),
        "P-BB-21-3: render path"
    );
    let stats = read_image(&png).expect("oracle reads rendered PNG");
    assert_eq!((stats.width, stats.height), (32, 24));
    assert!(
        stats.mean_luma > 0.001,
        "P-BB-21-3: workbench render must not be black: {stats:?}"
    );
    assert!(
        stats.distinct_colors >= 2,
        "P-BB-21-3: workbench render should show box vs background: {stats:?}"
    );
    let content = render["content"].as_array().expect("content");
    let image_block = content
        .iter()
        .find(|b| b["type"] == json!("image"))
        .expect("P-BB-21-3: render attaches an image block");
    assert_eq!(image_block["mimeType"], json!("image/png"));
    let raw_png = base64::engine::general_purpose::STANDARD
        .decode(image_block["data"].as_str().expect("base64 data"))
        .expect("decode image base64");
    assert_eq!(
        raw_png,
        fs::read(&png).expect("read png"),
        "P-BB-21-3: attached image must equal rendered file"
    );
    assert!(
        raw_png.starts_with(b"\x89PNG\r\n\x1a\n"),
        "P-BB-21-3: PNG magic"
    );

    // Bad Blood code reports BLOOD_COMPILE_ERROR through the compact CLI envelope.
    let bad = mcp_tool_raw(
        &mut c,
        "ba_run",
        json!({"session": "mcprun", "code": "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let x =\n}\n"}),
    );
    assert_eq!(bad["isError"], json!(true), "P-BB-21-3: {bad}");
    let bad_json = compact_json(&bad);
    assert_eq!(bad_json["ok"], json!(false), "P-BB-21-3: {bad_json}");
    assert_eq!(
        bad_json["error"]["code"],
        json!("BLOOD_COMPILE_ERROR"),
        "P-BB-21-3: compile error code: {bad_json}"
    );

    // Source-combination validation happens before exec.
    let both = mcp_tool_raw(
        &mut c,
        "ba_run",
        json!({"code": "use baku; pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {}",
               "path": "x.blood"}),
    );
    assert_eq!(both["isError"], json!(true));
    assert_eq!(
        compact_err_code(&both),
        "VALIDATION_ERROR",
        "P-BB-21-3: code+path rejected: {both}"
    );

    // Shut the session down cleanly through the compact surface.
    let shutdown = mcp_tool_raw(
        &mut c,
        "ba_call",
        json!({"session": "mcprun", "command": "session.shutdown", "params": {}}),
    );
    assert_eq!(shutdown["isError"], json!(false), "P-BB-21-3: {shutdown}");
    let record = session_record_path(&sb.runtime_dir, "mcprun");
    assert!(
        wait_until(
            Duration::from_secs(15),
            Duration::from_millis(50),
            "mcprun record gone",
            || !record.exists()
        )
        .is_ok(),
        "P-BB-21-3: session shutdown removes the record"
    );
    let exit = c.close(Duration::from_secs(15)).expect("close");
    assert_eq!(exit, Some(0));
}

// ---------------------------------------------------------------------------
// P-BB-21-4: compact tool path confinement, image/read/ls and guide
// ---------------------------------------------------------------------------

/// P-BB-21-4: `ba_status ls/read/image` confines paths under root (traversal,
/// absolute escape, symlink escape, non-image rejected), valid PNG attaches a
/// matching image block, `ba_guide` discovery/errors work, and save_script stays
/// inside root.
#[test]
fn p_bb_21_4_mcp_paths_and_status_confinement() {
    let sb = Sandbox::new("t21-mcp-paths").expect("sandbox");
    let root = sb.work_dir.clone();
    let root_s = root.to_string_lossy().into_owned();
    sb.write_file("inside.txt", b"hello-t21\n").expect("inside");
    sb.write_file("sub/inner.txt", b"nested\n").expect("inner");
    write_solid_png(&sb.path("img.png"), 8, 8, [10, 20, 30, 255]).expect("png");
    let outside = sb.root.join("outside");
    fs::create_dir_all(&outside).expect("outside dir");
    fs::write(outside.join("outside.txt"), b"secret\n").expect("outside txt");
    write_solid_png(&outside.join("outside.png"), 4, 4, [1, 2, 3, 255]).expect("outside png");
    symlink(outside.join("outside.png"), sb.path("escape.png")).expect("symlink png");
    symlink(outside.join("outside.txt"), sb.path("escape.txt")).expect("symlink txt");

    let mut c = start_mcp(&sb, &[], &[("BAKU_MCP_AUTOSTART", "0")]);
    c.initialize().expect("initialize");

    // ls lists sorted entries under root.
    let ls = mcp_tool_raw(&mut c, "ba_status", json!({"action": "ls", "root": root_s}));
    assert_eq!(ls["isError"], json!(false), "P-BB-21-4: {ls}");
    let ls_out = compact_json(&ls);
    assert_eq!(ls_out["ok"], json!(true), "P-BB-21-4: {ls_out}");
    let entries = ls_out["entries"].as_array().expect("entries");
    let names: Vec<&str> = entries.iter().filter_map(|e| e["name"].as_str()).collect();
    let mut sorted = names.clone();
    sorted.sort_unstable();
    assert_eq!(names, sorted, "P-BB-21-4: ls entries must be sorted");
    assert!(names.contains(&"inside.txt"));
    assert!(names.contains(&"sub"));
    assert!(names.contains(&"img.png"));
    let inside_entry = entries
        .iter()
        .find(|e| e["name"] == json!("inside.txt"))
        .expect("inside entry");
    assert_eq!(inside_entry["kind"], json!("file"));
    assert_eq!(inside_entry["bytes"], json!(10));
    let sub_entry = entries
        .iter()
        .find(|e| e["name"] == json!("sub"))
        .expect("sub entry");
    assert_eq!(sub_entry["kind"], json!("dir"));

    // read succeeds inside root and returns exact text.
    let read = mcp_tool_raw(
        &mut c,
        "ba_status",
        json!({"action": "read", "root": root_s, "path": "inside.txt"}),
    );
    assert_eq!(read["isError"], json!(false), "P-BB-21-4: {read}");
    assert_eq!(compact_text(&read), "hello-t21\n");
    let read_sub = mcp_tool_raw(
        &mut c,
        "ba_status",
        json!({"action": "read", "root": root_s, "path": "sub/inner.txt"}),
    );
    assert_eq!(compact_text(&read_sub), "nested\n");

    // Traversal, absolute escape, symlink escape and missing root are denied.
    let abs_outside = outside.join("outside.txt");
    for (args, label) in [
        (
            json!({"action": "read", "root": root_s, "path": "../outside/outside.txt"}),
            "traversal",
        ),
        (
            json!({"action": "read", "root": root_s, "path": abs_outside.to_string_lossy()}),
            "absolute escape",
        ),
        (
            json!({"action": "read", "root": root_s, "path": "escape.txt"}),
            "symlink escape",
        ),
    ] {
        let res = mcp_tool_raw(&mut c, "ba_status", args);
        assert_eq!(res["isError"], json!(true), "P-BB-21-4: {label}: {res}");
        assert_eq!(
            compact_err_code(&res),
            "PERMISSION_DENIED",
            "P-BB-21-4: {label} code: {res}"
        );
    }
    let no_root = mcp_tool_raw(
        &mut c,
        "ba_status",
        json!({"action": "read", "path": "inside.txt"}),
    );
    assert_eq!(no_root["isError"], json!(true));
    assert_eq!(compact_err_code(&no_root), "VALIDATION_ERROR");

    // image action attaches exact PNG bytes; non-image and escapes are rejected.
    let image = mcp_tool_raw(
        &mut c,
        "ba_status",
        json!({"action": "image", "root": root_s, "path": "img.png"}),
    );
    assert_eq!(image["isError"], json!(false), "P-BB-21-4: {image}");
    let meta = compact_json(&image);
    assert_eq!(meta["ok"], json!(true));
    assert_eq!(
        meta["bytes"],
        json!(fs::metadata(sb.path("img.png")).unwrap().len())
    );
    let image_block = image["content"]
        .as_array()
        .expect("content")
        .iter()
        .find(|b| b["type"] == json!("image"))
        .expect("image block");
    assert_eq!(image_block["mimeType"], json!("image/png"));
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(image_block["data"].as_str().unwrap())
        .expect("decode");
    assert_eq!(decoded, fs::read(sb.path("img.png")).unwrap());
    assert_eq!(read_image(&sb.path("img.png")).unwrap().width, 8);

    let non_image = mcp_tool_raw(
        &mut c,
        "ba_status",
        json!({"action": "image", "root": root_s, "path": "inside.txt"}),
    );
    assert_eq!(non_image["isError"], json!(true));
    assert_eq!(compact_err_code(&non_image), "IO_ERROR");
    let escape_image = mcp_tool_raw(
        &mut c,
        "ba_status",
        json!({"action": "image", "root": root_s, "path": "escape.png"}),
    );
    assert_eq!(escape_image["isError"], json!(true));
    assert_eq!(compact_err_code(&escape_image), "PERMISSION_DENIED");
    let traversal_image = mcp_tool_raw(
        &mut c,
        "ba_status",
        json!({"action": "image", "root": root_s, "path": "../outside/outside.png"}),
    );
    assert_eq!(compact_err_code(&traversal_image), "PERMISSION_DENIED");

    // sessions action works locally without daemons.
    let sessions = mcp_tool_raw(&mut c, "ba_status", json!({"action": "sessions"}));
    assert_eq!(sessions["isError"], json!(false), "P-BB-21-4: {sessions}");
    let sessions_json = compact_json(&sessions);
    assert_eq!(
        sessions_json["sessions"],
        json!([]),
        "P-BB-21-4: {sessions_json}"
    );

    // guide discovery and unknown command.
    let search = mcp_tool_raw(&mut c, "ba_guide", json!({"search": "render.frame"}));
    assert_eq!(search["isError"], json!(false), "P-BB-21-4: {search}");
    let search_text = compact_text(&search);
    assert!(
        search_text.contains("render.frame"),
        "P-BB-21-4: guide search should find render.frame: {search_text}"
    );
    let describe = mcp_tool_raw(&mut c, "ba_guide", json!({"describe": "program.run"}));
    assert_eq!(describe["isError"], json!(false), "P-BB-21-4: {describe}");
    let describe_text = compact_text(&describe);
    assert!(
        describe_text.contains("program.run"),
        "P-BB-21-4: describe program.run: {describe_text}"
    );
    let bad_describe = mcp_tool_raw(&mut c, "ba_guide", json!({"describe": "no.such.command"}));
    assert_eq!(bad_describe["isError"], json!(true));
    assert_eq!(compact_err_code(&bad_describe), "UNKNOWN_COMMAND");

    // ba_run source checks and save_script confinement happen before execution.
    let missing = mcp_tool_raw(&mut c, "ba_run", json!({"session": "x"}));
    assert_eq!(missing["isError"], json!(true));
    assert_eq!(compact_err_code(&missing), "VALIDATION_ERROR");
    let escape = mcp_tool_raw(
        &mut c,
        "ba_run",
        json!({
            "session": "x",
            "code": "use baku; pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {}",
            "save_script": "../escape.blood",
            "root": root_s
        }),
    );
    assert_eq!(escape["isError"], json!(true), "P-BB-21-4: {escape}");
    assert_eq!(compact_err_code(&escape), "IO_ERROR");
    assert!(
        !sb.root.join("escape.blood").exists(),
        "P-BB-21-4: save_script traversal must not write outside root"
    );
    let symlink_escape = mcp_tool_raw(
        &mut c,
        "ba_run",
        json!({
            "session": "x",
            "code": "use baku; pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {}",
            "save_script": "escape.txt",
            "root": root_s
        }),
    );
    assert_eq!(symlink_escape["isError"], json!(true));
    assert_eq!(compact_err_code(&symlink_escape), "IO_ERROR");
    assert_eq!(
        fs::read_to_string(outside.join("outside.txt")).unwrap(),
        "secret\n",
        "P-BB-21-4: symlink target must stay untouched"
    );

    let exit = c.close(Duration::from_secs(15)).expect("close");
    assert_eq!(exit, Some(0));
}

// ---------------------------------------------------------------------------
// P-BB-21-5: pooled sessions, keys, pending resets and reconnect
// ---------------------------------------------------------------------------

/// P-BB-21-5: modern MCP pooled sessions: named reset reuses one worker PID,
/// separate sessions isolate scenes, anonymous keyed reset is lazily pending
/// without a worker, key replay/clash semantics, materialization, reconnect
/// preserves workers, shutdown removes records/locks, and --no-start never spawns.
#[test]
fn p_bb_21_5_mcp_pooled_sessions_keys_and_reconnect() {
    let sb = Sandbox::new("t21-mcp-pool").expect("sandbox");
    let mut c = start_mcp(&sb, &["--session", "pooled"], &[]);

    // Named reset creates a worker.
    let res = mcp_modern_tool(
        &mut c,
        "session_reset",
        json!({"session": "pool-a", "width": 320, "height": 240}),
    );
    let v = tool_structured(&res).clone();
    assert_eq!(v["session"], json!("pool-a"), "P-BB-21-5: {v}");
    assert_eq!(v["object_count"], json!(0));
    assert_eq!(v["resolution"], json!([320, 240, 100]));
    assert_eq!(v["fps"], json!(24));
    let lock_a = life_lock_path(&sb.runtime_dir, "pool-a");
    let pid_a = lock_holder_pid(&lock_a).expect("pool-a worker pid");
    assert!(session_record_path(&sb.runtime_dir, "pool-a").exists());

    // A second reset of the same live named session reuses the same worker PID.
    let res = mcp_modern_tool(
        &mut c,
        "session_reset",
        json!({"session": "pool-a", "width": 640, "height": 240}),
    );
    let v = tool_structured(&res).clone();
    assert_eq!(v["resolution"], json!([640, 240, 100]));
    assert_eq!(
        lock_holder_pid(&lock_a),
        Some(pid_a),
        "P-BB-21-5: named reset reuses one live worker"
    );

    // A second named session gets a distinct worker.
    let res = mcp_modern_tool(
        &mut c,
        "session_reset",
        json!({"session": "pool-b", "width": 96, "height": 64}),
    );
    let v = tool_structured(&res).clone();
    assert_eq!(v["session"], json!("pool-b"));
    let lock_b = life_lock_path(&sb.runtime_dir, "pool-b");
    let pid_b = lock_holder_pid(&lock_b).expect("pool-b worker pid");
    assert_ne!(
        pid_b, pid_a,
        "P-BB-21-5: distinct sessions own distinct workers"
    );

    // Scene isolation via compact ba_run and scene.inspect.
    let add_script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("PoolBox", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.0)?
}
"#;
    let run = mcp_modern_tool_raw(
        &mut c,
        "ba_run",
        json!({"session": "pool-a", "code": add_script}),
    );
    assert_eq!(run["isError"], json!(false), "P-BB-21-5: {run}");
    let inspected_a = mcp_modern_tool_raw(
        &mut c,
        "ba_call",
        json!({
            "session": "pool-a",
            "command": "scene.inspect",
            "params": {"type_filter": ["MESH"], "limit": 10}
        }),
    );
    let ia = compact_json(&inspected_a);
    assert_eq!(ia["objects_total"], json!(1), "P-BB-21-5: {ia}");
    let inspected_b = mcp_modern_tool_raw(
        &mut c,
        "ba_call",
        json!({
            "session": "pool-b",
            "command": "scene.inspect",
            "params": {"type_filter": ["MESH"], "limit": 10}
        }),
    );
    let ib = compact_json(&inspected_b);
    assert_eq!(ib["objects_total"], json!(0), "P-BB-21-5: {ib}");

    // Anonymous keyed reset is lazy/pending and starts no worker.
    let res = mcp_modern_tool(
        &mut c,
        "session_reset",
        json!({"width": 128, "height": 96, "request_key": "anon-k1"}),
    );
    let pending = tool_structured(&res).clone();
    assert_eq!(pending["state"], json!("pending"), "P-BB-21-5: {pending}");
    let s1 = pending["session"]
        .as_str()
        .expect("pending session id")
        .to_owned();
    let expires = pending["expires_at"].as_u64().expect("expires_at");
    assert!(s1.starts_with('s'), "P-BB-21-5: generated id {s1}");
    assert!(
        !session_record_path(&sb.runtime_dir, &s1).exists()
            && !life_lock_path(&sb.runtime_dir, &s1).exists(),
        "P-BB-21-5: pending reset must not create a record or lock"
    );

    // Same key+args replays the same pending receipt without a new session.
    let replay = mcp_modern_tool(
        &mut c,
        "session_reset",
        json!({"width": 128, "height": 96, "request_key": "anon-k1"}),
    );
    let rv = tool_structured(&replay).clone();
    assert_eq!(rv["session"], json!(s1), "P-BB-21-5: key replay session");
    assert_eq!(rv["state"], json!("pending"));
    assert_eq!(rv["expires_at"], json!(expires));
    assert!(
        !session_record_path(&sb.runtime_dir, &s1).exists(),
        "P-BB-21-5: replay must not materialize the pending reset"
    );
    // Same key with different args is refused without touching state.
    let clash = mcp_modern_tool(
        &mut c,
        "session_reset",
        json!({"width": 160, "height": 96, "request_key": "anon-k1"}),
    );
    assert_eq!(clash["isError"], json!(true), "P-BB-21-5: {clash}");
    assert_eq!(
        tool_error_code(&clash).as_deref(),
        Some("INVALID_STATE"),
        "P-BB-21-5: key clash: {clash}"
    );
    assert!(!session_record_path(&sb.runtime_dir, &s1).exists());

    // session_list sees both running sessions and the pending one.
    let list = mcp_modern_tool(&mut c, "session_list", json!({}));
    let lv = tool_structured(&list).clone();
    let sessions: Vec<&str> = lv["sessions"]
        .as_array()
        .expect("sessions")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert_eq!(
        sessions,
        vec!["pool-a", "pool-b", s1.as_str()],
        "P-BB-21-5: session_list"
    );
    let entries = lv["entries"].as_array().expect("entries");
    let pending_entry = entries
        .iter()
        .find(|e| e["session"] == json!(s1))
        .expect("pending entry");
    assert_eq!(
        pending_entry["state"],
        json!("pending"),
        "P-BB-21-5: {pending_entry}"
    );
    let running_entry = entries
        .iter()
        .find(|e| e["session"] == json!("pool-a"))
        .expect("running entry");
    assert_eq!(running_entry["state"], json!("running"));
    assert_eq!(running_entry["pid"], json!(pid_a));

    // First materializing call creates the pending worker.
    let inspect = mcp_modern_tool(&mut c, "scene_inspect", json!({"session": s1}));
    let iv = tool_structured(&inspect).clone();
    assert_eq!(iv["objects_total"], json!(0), "P-BB-21-5: {iv}");
    let lock_s1 = life_lock_path(&sb.runtime_dir, &s1);
    let pid_s1 = lock_holder_pid(&lock_s1).expect("pending worker pid after materialize");
    assert!(session_record_path(&sb.runtime_dir, &s1).exists());
    assert_ne!(pid_s1, pid_a);
    assert_ne!(pid_s1, pid_b);

    // Replaying the original key after materialization still answers the stored
    // pending reply and must not reset or restart the live worker.
    let replay2 = mcp_modern_tool(
        &mut c,
        "session_reset",
        json!({"width": 128, "height": 96, "request_key": "anon-k1"}),
    );
    let rv2 = tool_structured(&replay2).clone();
    assert_eq!(rv2["session"], json!(s1));
    assert_eq!(rv2["state"], json!("pending"));
    assert_eq!(rv2["expires_at"], json!(expires));
    assert_eq!(
        lock_holder_pid(&lock_s1),
        Some(pid_s1),
        "P-BB-21-5: key replay after materialization must not restart the worker"
    );

    // Named keyed reset replays and refuses conflicting args.
    let nk1 = mcp_modern_tool(
        &mut c,
        "session_reset",
        json!({"session": "pool-a", "width": 320, "height": 240, "request_key": "nk1"}),
    );
    let nv1 = tool_structured(&nk1).clone();
    assert_eq!(nv1["session"], json!("pool-a"));
    assert_eq!(nv1["resolution"], json!([320, 240, 100]));
    assert_eq!(lock_holder_pid(&lock_a), Some(pid_a));
    let nk2 = mcp_modern_tool(
        &mut c,
        "session_reset",
        json!({"session": "pool-a", "width": 320, "height": 240, "request_key": "nk1"}),
    );
    let nv2 = tool_structured(&nk2).clone();
    assert_eq!(nv2["session"], json!("pool-a"));
    assert_eq!(nv2["resolution"], json!([320, 240, 100]));
    assert_eq!(lock_holder_pid(&lock_a), Some(pid_a));
    let nk_clash = mcp_modern_tool(
        &mut c,
        "session_reset",
        json!({"session": "pool-a", "width": 640, "height": 240, "request_key": "nk1"}),
    );
    assert_eq!(nk_clash["isError"], json!(true));
    assert_eq!(tool_error_code(&nk_clash).as_deref(), Some("INVALID_STATE"));
    assert_eq!(lock_holder_pid(&lock_a), Some(pid_a));
    // The named reset cleared the scene.
    let inspected_after = mcp_modern_tool_raw(
        &mut c,
        "ba_call",
        json!({
            "session": "pool-a",
            "command": "scene.inspect",
            "params": {"type_filter": ["MESH"], "limit": 10}
        }),
    );
    assert_eq!(compact_json(&inspected_after)["objects_total"], json!(0));

    // Reconnect with a fresh MCP process: workers and sessions survive.
    let exit = c.close(Duration::from_secs(15)).expect("close first mcp");
    assert_eq!(exit, Some(0), "P-BB-21-5: clean close before reconnect");
    let mut c2 = start_mcp(&sb, &["--session", "pooled"], &[]);
    let list2 = mcp_modern_tool(&mut c2, "session_list", json!({}));
    let lv2 = tool_structured(&list2).clone();
    let sessions2: Vec<&str> = lv2["sessions"]
        .as_array()
        .expect("sessions")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert_eq!(sessions2, vec!["pool-a", "pool-b", s1.as_str()]);
    let info = mcp_modern_tool_raw(
        &mut c2,
        "ba_call",
        json!({"session": "pool-a", "command": "session.info", "params": {}}),
    );
    assert_eq!(info["isError"], json!(false), "P-BB-21-5: {info}");
    let info_json = compact_json(&info);
    assert_eq!(info_json["session_id"], json!("pool-a"));
    assert_eq!(
        info_json["pid"],
        json!(pid_a),
        "P-BB-21-5: reconnect keeps worker"
    );
    assert_eq!(lock_holder_pid(&lock_s1), Some(pid_s1));

    // Strict --no-start never spawns a ghost session.
    let ghost = mcp_modern_tool_raw(
        &mut c2,
        "ba_call",
        json!({
            "session": "ghost",
            "command": "session.info",
            "args": ["--no-start"],
            "params": {}
        }),
    );
    assert_eq!(ghost["isError"], json!(true), "P-BB-21-5: {ghost}");
    assert_eq!(compact_err_code(&ghost), "NOT_FOUND");
    assert!(!session_record_path(&sb.runtime_dir, "ghost").exists());

    // session_shutdown stops pool-b and removes record + lock.
    let shutdown = mcp_modern_tool(&mut c2, "session_shutdown", json!({"session": "pool-b"}));
    let sv = tool_structured(&shutdown).clone();
    assert_eq!(sv["bye"], json!(true), "P-BB-21-5: {sv}");
    assert_eq!(sv["session_id"], json!("pool-b"));
    let rec_b = session_record_path(&sb.runtime_dir, "pool-b");
    assert!(
        wait_until(
            Duration::from_secs(15),
            Duration::from_millis(50),
            "pool-b shutdown cleanup",
            || !rec_b.exists() && !lock_b.exists() && !is_flock_held(&lock_b)
        )
        .is_ok(),
        "P-BB-21-5: pool-b record/lock must be removed"
    );
    assert_eq!(lock_holder_pid(&lock_a), Some(pid_a));
    assert_eq!(lock_holder_pid(&lock_s1), Some(pid_s1));
    let list3 = mcp_modern_tool(&mut c2, "session_list", json!({}));
    let lv3 = tool_structured(&list3).clone();
    let sessions3: Vec<&str> = lv3["sessions"]
        .as_array()
        .expect("sessions")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert_eq!(sessions3, vec!["pool-a", s1.as_str()]);

    // Cleanly shut the remaining sessions.
    for name in ["pool-a", s1.as_str()] {
        let res = mcp_modern_tool(&mut c2, "session_shutdown", json!({"session": name}));
        let v = tool_structured(&res).clone();
        assert_eq!(v["bye"], json!(true), "P-BB-21-5: shutdown {name}: {v}");
        let record = session_record_path(&sb.runtime_dir, name);
        let lock = life_lock_path(&sb.runtime_dir, name);
        assert!(
            wait_until(
                Duration::from_secs(15),
                Duration::from_millis(50),
                "session shutdown cleanup",
                || !record.exists() && !lock.exists() && !is_flock_held(&lock)
            )
            .is_ok(),
            "P-BB-21-5: {name} cleanup"
        );
    }
    let exit = c2.close(Duration::from_secs(15)).expect("close second mcp");
    assert_eq!(exit, Some(0));
}

// ---------------------------------------------------------------------------
// P-BB-21-6: fixed socket, strict no-start, broken config key handling
// ---------------------------------------------------------------------------

/// P-BB-21-6: a fixed `BAKU_SOCKET` MCP serves exactly its daemon identity and
/// refuses implicit creation under `BAKU_MCP_AUTOSTART=0`; a malformed config
/// never leaves a worker or poisons a request key, so the same key succeeds once
/// the config is valid.
#[test]
fn p_bb_21_6_mcp_fixed_socket_strict_and_broken_config() {
    let sb = Sandbox::new("t21-mcp-fixed").expect("sandbox");
    let mut daemon = Daemon::start_in(&sb, DaemonOpts::supervised("fixed")).expect("daemon");
    let socket_s = daemon.socket().to_string_lossy().into_owned();
    let token = daemon.token().expect("supervised token").to_owned();
    let daemon_pid = daemon.pid();
    let mut c = start_mcp(
        &sb,
        &[],
        &[
            ("BAKU_SOCKET", &socket_s),
            ("BAKU_TOKEN", &token),
            ("BAKU_MCP_AUTOSTART", "0"),
        ],
    );
    let list = mcp_modern_tool(&mut c, "session_list", json!({}));
    let lv = tool_structured(&list).clone();
    assert_eq!(
        lv["sessions"],
        json!(["fixed"]),
        "P-BB-21-6: fixed socket lists its single identity: {lv}"
    );
    let strict = mcp_modern_tool(
        &mut c,
        "session_reset",
        json!({"width": 320, "height": 240}),
    );
    assert_eq!(strict["isError"], json!(true), "P-BB-21-6: {strict}");
    assert_eq!(
        tool_error_code(&strict).as_deref(),
        Some("INVALID_STATE"),
        "P-BB-21-6: strict no-start refuses unnamed creation: {strict}"
    );
    let info = mcp_modern_tool(&mut c, "session_info", json!({"session": "fixed"}));
    let iv = tool_structured(&info).clone();
    assert_eq!(iv["session_id"], json!("fixed"));
    assert_eq!(
        iv["pid"],
        json!(daemon_pid),
        "P-BB-21-6: fixed socket reaches the supervised daemon"
    );
    let exit = c.close(Duration::from_secs(15)).expect("close fixed mcp");
    assert_eq!(exit, Some(0));
    daemon.finish().expect("P-BB-21-6 M-ALL-3 fixed daemon");

    // Broken config: a named keyed reset fails without spawning or poisoning the key.
    let sb2 = Sandbox::with_opts(
        "t21-mcp-badcfg",
        SandboxOpts {
            explicit_config: true,
            ..SandboxOpts::default()
        },
    )
    .expect("sandbox2");
    let cfg = sb2.config_file.clone().expect("explicit config path");
    fs::write(&cfg, b"{ not valid json").expect("write bad config");
    let mut c2 = start_mcp(&sb2, &["--session", "cfg"], &[]);
    let failed = mcp_modern_tool(
        &mut c2,
        "session_reset",
        json!({"session": "cfg", "width": 320, "height": 240, "request_key": "cfg-key"}),
    );
    assert_eq!(
        failed["isError"],
        json!(true),
        "P-BB-21-6: broken config must fail: {failed}"
    );
    let fv = &failed["structuredContent"];
    assert_eq!(fv["ok"], json!(false));
    assert!(
        fv["code"].as_str().is_some_and(|c| !c.is_empty()),
        "P-BB-21-6: broken config error code: {failed}"
    );
    assert!(
        !session_record_path(&sb2.runtime_dir, "cfg").exists(),
        "P-BB-21-6: broken config must not leave a session record"
    );
    assert!(
        !is_flock_held(&life_lock_path(&sb2.runtime_dir, "cfg")),
        "P-BB-21-6: broken config must not leave a worker lock"
    );

    // Fix config and retry the same key + args: succeeds because the key was not poisoned.
    fs::write(&cfg, b"{\"gpu\":false,\"idle_shutdown_secs\":0}\n").expect("write good config");
    let ok = mcp_modern_tool(
        &mut c2,
        "session_reset",
        json!({"session": "cfg", "width": 320, "height": 240, "request_key": "cfg-key"}),
    );
    let ov = tool_structured(&ok).clone();
    assert_eq!(ov["session"], json!("cfg"), "P-BB-21-6: {ov}");
    assert_eq!(ov["resolution"], json!([320, 240, 100]));
    let lock = life_lock_path(&sb2.runtime_dir, "cfg");
    assert!(
        lock_holder_pid(&lock).is_some(),
        "P-BB-21-6: cfg worker after retry"
    );
    assert!(session_record_path(&sb2.runtime_dir, "cfg").exists());
    let shutdown = mcp_modern_tool(&mut c2, "session_shutdown", json!({"session": "cfg"}));
    assert_eq!(tool_structured(&shutdown)["bye"], json!(true));
    let record = session_record_path(&sb2.runtime_dir, "cfg");
    assert!(
        wait_until(
            Duration::from_secs(15),
            Duration::from_millis(50),
            "cfg shutdown cleanup",
            || !record.exists() && !lock.exists() && !is_flock_held(&lock)
        )
        .is_ok(),
        "P-BB-21-6: cfg cleanup"
    );
    let exit = c2.close(Duration::from_secs(15)).expect("close badcfg mcp");
    assert_eq!(exit, Some(0));
}

// ---------------------------------------------------------------------------
// P-BB-21-7: BKU1 SessionInfo / RenderFrame cache / ProgramRun
// ---------------------------------------------------------------------------

/// P-BB-21-7: BKU1 `0x0f SessionInfo` (token flag + digest), `0x10 RenderFrame`
/// workbench PNG with `BAKU_FRAME_STORE` cache hit/invalidation + scene guard,
/// `0x1b ProgramRun` real Blood execution + cache + compile error, wrong-token
/// `0x80 AUTH_ERROR` and M-ALL-3 clean daemon finish.
#[test]
fn p_bb_21_7_bku1_session_info_render_cache_and_program_run() {
    let store = tempfile::tempdir().expect("frame store tempdir");
    let sb = Sandbox::with_opts(
        "t21-bku1",
        SandboxOpts {
            extra_env: vec![(
                "BAKU_FRAME_STORE".to_owned(),
                store.path().to_string_lossy().into_owned(),
            )],
            ..SandboxOpts::default()
        },
    )
    .expect("sandbox");
    let mut daemon = Daemon::start_in(&sb, DaemonOpts::supervised("bku1")).expect("daemon");
    let token = daemon.token().expect("token").to_owned();

    sb.ba_json(
        "bku1",
        "session.reset",
        &json!({"width": 32, "height": 24, "samples": 1}),
    )
    .expect("reset")
    .assert_ok("P-BB-21-7");
    sb.run_blood("bku1", SCENE_SCRIPT, &[])
        .expect("run scene")
        .assert_ok("P-BB-21-7");

    // 0x0f SessionInfo without digest.
    let info_body = session_info_body("bku1", false, None);
    let frame =
        bku1_call(daemon.socket(), 0x0f, 0x11, Some(&token), &info_body).expect("session info");
    assert_eq!(frame.op, 0x8f, "P-BB-21-7: SessionInfo reply op");
    assert_eq!(frame.id, 0x11);
    assert_eq!(frame.flags, 0);
    assert_eq!(frame.reserved, 0);
    let info = parse_session_info(&frame.body).expect("parse session info");
    assert_eq!(info.session_id, "bku1", "P-BB-21-7: {info:?}");
    assert_eq!(info.pid, daemon.pid(), "P-BB-21-7: {info:?}");
    assert!(info.producer_generation >= 1, "P-BB-21-7: {info:?}");
    assert!(!info.scene.is_empty(), "P-BB-21-7: {info:?}");
    assert!(
        info.filepath.is_empty(),
        "P-BB-21-7: reset clears filepath: {info:?}"
    );
    assert!(
        info.dirty,
        "P-BB-21-7: script edits make the scene dirty: {info:?}"
    );
    assert_eq!(info.sequence_digest, None);

    let info_digest = parse_session_info(
        &bku1_call(
            daemon.socket(),
            0x0f,
            0x12,
            Some(&token),
            &session_info_body("bku1", true, None),
        )
        .expect("session info digest")
        .body,
    )
    .expect("parse digest info");
    let digest = info_digest
        .sequence_digest
        .expect("want_digest=true returns a digest");
    assert!(
        !digest.is_empty() && digest.bytes().all(|b| b.is_ascii_hexdigit()),
        "P-BB-21-7: digest must be hex: {digest:?}"
    );

    // 0x10 RenderFrame workbench PNG, cached on repeat, invalidated by an edit.
    let png = sb.path("bku1.png");
    let png_s = png.to_string_lossy().into_owned();
    let spec = RenderFrameSpec {
        session: "bku1",
        frame: 0,
        width: 32,
        height: 24,
        percentage: 100,
        samples: 1,
        engine: 2,
        device: 1,
        file_format: 0,
        film_transparent: false,
        camera: None,
        scene: None,
        passes: &[],
        path: Some(&png_s),
        use_cache: true,
    };
    let payload = render_frame_payload(&spec);
    let frame =
        bku1_call(daemon.socket(), 0x10, 0x13, Some(&token), &payload).expect("render frame");
    assert_eq!(frame.op, 0x90, "P-BB-21-7: RenderFrame reply op");
    assert_eq!(frame.id, 0x13);
    let receipt = parse_render_frame(&frame.body).expect("parse render frame");
    assert_eq!(receipt.path, png_s, "P-BB-21-7: {receipt:?}");
    assert_eq!(receipt.frame, 0);
    assert_eq!(receipt.width, 32);
    assert_eq!(receipt.height, 24);
    assert_eq!(receipt.file_format, 0);
    let file_len = fs::metadata(&png).expect("rendered png").len();
    assert_eq!(receipt.bytes, file_len);
    assert!(!receipt.cached, "P-BB-21-7: first render is a cache miss");
    assert!(receipt.producer_generation >= 1);
    let stats = read_image(&png).expect("oracle reads workbench PNG");
    assert_eq!((stats.width, stats.height), (32, 24));
    assert!(stats.mean_luma > 0.001, "P-BB-21-7: not blank: {stats:?}");
    assert!(
        stats.distinct_colors >= 2,
        "P-BB-21-7: shaded box: {stats:?}"
    );

    let frame2 = bku1_call(daemon.socket(), 0x10, 0x14, Some(&token), &payload)
        .expect("render frame cached");
    let receipt2 = parse_render_frame(&frame2.body).expect("parse cached receipt");
    assert!(receipt2.cached, "P-BB-21-7: identical render hits cache");
    assert_eq!(receipt2.path, png_s);
    assert_eq!(receipt2.bytes, receipt.bytes);
    assert_eq!(receipt2.producer_generation, receipt.producer_generation);

    let move_script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let o = s.object("Crate")?
    let _ = o.at(1.0, 0.0, 0.0)?
}
"#;
    sb.run_blood("bku1", move_script, &[])
        .expect("move crate")
        .assert_ok("P-BB-21-7");
    let frame3 = bku1_call(daemon.socket(), 0x10, 0x15, Some(&token), &payload)
        .expect("render frame after edit");
    let receipt3 = parse_render_frame(&frame3.body).expect("parse receipt after edit");
    assert!(
        !receipt3.cached,
        "P-BB-21-7: scene edit invalidates the cached frame"
    );
    assert!(
        receipt3.producer_generation > receipt.producer_generation,
        "P-BB-21-7: producer generation advances"
    );

    // Scene guard error is INVALID_STATE on op 0x80.
    let bad_guard = RenderFrameSpec {
        scene: Some("NoSuchScene"),
        ..spec
    };
    let guard_frame = bku1_call(
        daemon.socket(),
        0x10,
        0x16,
        Some(&token),
        &render_frame_payload(&bad_guard),
    )
    .expect("scene guard render");
    assert_eq!(guard_frame.op, 0x80, "P-BB-21-7: scene guard error op");
    assert_eq!(guard_frame.id, 0x16);
    let (code, message, _) = parse_error_body(&guard_frame.body).expect("error body");
    assert_eq!(code, "INVALID_STATE", "P-BB-21-7: scene guard code");
    assert!(!message.is_empty());

    // 0x1b ProgramRun executes real Blood on the daemon and caches artifacts.
    let program = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("ProgBox", 1.0, 1.0, 1.0)?.at(2.0, 0.0, 0.0)?
}
"#;
    let prog_payload = program_run_payload("bku1", 1, program, &sb.work_dir);
    let frame =
        bku1_call(daemon.socket(), 0x1b, 0x17, Some(&token), &prog_payload).expect("program run");
    assert_eq!(frame.op, 0x9b, "P-BB-21-7: ProgramRun reply op");
    assert_eq!(frame.id, 0x17);
    let run1 = parse_program_run(&frame.body).expect("parse program run");
    assert!(!run1.cache_hit, "P-BB-21-7: first program run compile miss");
    assert!(!run1.artifact_hash.is_empty(), "P-BB-21-7: artifact hash");
    for timing in [
        run1.compile_ms,
        run1.dlopen_exec_ms,
        run1.sync_ms,
        run1.flush_ms,
        run1.worker_render_ms,
    ] {
        assert!(
            timing.is_finite() && timing >= 0.0,
            "P-BB-21-7: invalid timing {timing} in {run1:?}"
        );
    }
    let frame2 = bku1_call(daemon.socket(), 0x1b, 0x18, Some(&token), &prog_payload)
        .expect("program run cached");
    let run2 = parse_program_run(&frame2.body).expect("parse cached program run");
    assert!(
        run2.cache_hit,
        "P-BB-21-7: second identical ProgramRun hits cache"
    );
    assert_eq!(run2.artifact_hash, run1.artifact_hash);

    let inspected = sb
        .ba_json(
            "bku1",
            "scene.inspect",
            &json!({"type_filter": ["MESH"], "limit": 10}),
        )
        .expect("inspect after program.run");
    inspected.assert_ok("P-BB-21-7");
    let insp = inspected.json().expect("inspect json");
    let names: Vec<&str> = insp["objects"]
        .as_array()
        .expect("objects")
        .iter()
        .filter_map(|o| o["name"].as_str())
        .collect();
    assert!(
        names.contains(&"ProgBox") && names.contains(&"Crate"),
        "P-BB-21-7: ProgramRun created ProgBox in the live scene: {names:?}"
    );

    // ProgramRun compile error -> 0x80 BLOOD_COMPILE_ERROR.
    let bad_program = "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let x =\n}\n";
    let bad_frame = bku1_call(
        daemon.socket(),
        0x1b,
        0x19,
        Some(&token),
        &program_run_payload("bku1", 1, bad_program, &sb.work_dir),
    )
    .expect("bad program run");
    assert_eq!(bad_frame.op, 0x80, "P-BB-21-7: compile error op");
    assert_eq!(bad_frame.id, 0x19);
    let (code, message, _) = parse_error_body(&bad_frame.body).expect("error body");
    assert_eq!(code, "BLOOD_COMPILE_ERROR", "P-BB-21-7: compile error code");
    assert!(!message.is_empty());

    // ProgramRun path mode with missing file -> 0x80 error.
    let missing_path = sb.path("does-not-exist.blood");
    let missing_frame = bku1_call(
        daemon.socket(),
        0x1b,
        0x1a,
        Some(&token),
        &program_run_payload("bku1", 0, &missing_path.to_string_lossy(), &sb.work_dir),
    )
    .expect("missing program path");
    assert_eq!(missing_frame.op, 0x80);
    assert_eq!(missing_frame.id, 0x1a);
    let (code, message, _) = parse_error_body(&missing_frame.body).expect("error body");
    assert!(!code.is_empty() && !message.is_empty());

    // Wrong / missing token -> 0x80 AUTH_ERROR echoing the request id.
    let wrong = bku1_call(
        daemon.socket(),
        0x0f,
        0x1b,
        Some("definitely-wrong-token"),
        &info_body,
    )
    .expect("wrong token");
    assert_eq!(wrong.op, 0x80, "P-BB-21-7: wrong token must fail");
    assert_eq!(wrong.id, 0x1b);
    let (code, message, _) = parse_error_body(&wrong.body).expect("error body");
    assert_eq!(code, "AUTH_ERROR", "P-BB-21-7: wrong token code");
    assert!(!message.is_empty());

    let mut client = Bku1Client::connect(daemon.socket(), None).expect("bku1 client");
    client
        .send(0x0f, 0x1c, None, &info_body)
        .expect("send no token");
    let missing_token = client.recv().expect("recv").expect("frame");
    assert_eq!(missing_token.op, 0x80, "P-BB-21-7: missing token must fail");
    assert_eq!(missing_token.id, 0x1c);
    let (code, _, _) = parse_error_body(&missing_token.body).expect("error body");
    assert_eq!(code, "AUTH_ERROR");

    daemon.finish().expect("P-BB-21-7 M-ALL-3 daemon finish");
}

// ---------------------------------------------------------------------------
// P-BB-21-8: BKU1 malformed frames and fragmented writes
// ---------------------------------------------------------------------------

/// P-BB-21-8: raw BKU1 framing failures (reserved, flags>2, unknown op, trailing
/// bytes, oversized declared length, truncated body + half close) answer 0x80
/// error frames with id 0; id 0 is a valid request id; fragmented magic/header/body
/// still decodes; wrong-token error echoes the parsed id.
#[test]
fn p_bb_21_8_bku1_malformed_frames_and_fragmentation() {
    let sb = Sandbox::new("t21-bku1-mal").expect("sandbox");
    let mut daemon = Daemon::start_in(&sb, DaemonOpts::supervised("mal")).expect("daemon");
    let token = daemon.token().expect("token").to_owned();
    let info_body = session_info_body("mal", false, None);

    // Fragmented valid request with id 0 is accepted and echoed.
    let reply = bku1_frame_chunked(daemon.socket(), 0x0f, 0, Some(&token), &info_body)
        .expect("fragmented request");
    assert_eq!(reply.op, 0x8f, "P-BB-21-8: fragmented request reply op");
    assert_eq!(reply.id, 0, "P-BB-21-8: id 0 is valid and echoed");
    let parsed = parse_session_info(&reply.body).expect("parse session info");
    assert_eq!(parsed.session_id, "mal");

    let (flags, body) = routed_body(Some(&token), &info_body);
    let raw_call = |op: u8, flags: u8, reserved: u16, id: u32, body: Vec<u8>| -> Bku1Frame {
        let mut stream = raw_unix(daemon.socket());
        stream.write_all(b"BKU1").expect("magic");
        let frame = Bku1Frame {
            op,
            flags,
            reserved,
            id,
            body,
        };
        stream.write_all(&frame.encode()).expect("frame");
        stream.flush().expect("flush");
        read_bku1_reply(&mut stream).expect("reply frame")
    };

    // Reserved nonzero -> error id 0.
    let reply = raw_call(0x0f, flags, 1, 7, body.clone());
    assert_eq!(reply.op, 0x80, "P-BB-21-8: reserved != 0");
    assert_eq!(reply.id, 0);
    let (code, _, _) = parse_error_body(&reply.body).expect("error body");
    assert_eq!(code, "SESSION_ERROR");

    // flags > 2 -> error id 0.
    let reply = raw_call(0x0f, 3, 0, 7, body.clone());
    assert_eq!(reply.op, 0x80, "P-BB-21-8: flags 3 invalid");
    assert_eq!(reply.id, 0);
    let (code, _, _) = parse_error_body(&reply.body).expect("error body");
    assert_eq!(code, "SESSION_ERROR");

    // Unknown op -> error id 0.
    let reply = raw_call(0x7e, 0, 0, 7, Vec::new());
    assert_eq!(reply.op, 0x80, "P-BB-21-8: unknown op");
    assert_eq!(reply.id, 0);
    let (code, _, _) = parse_error_body(&reply.body).expect("error body");
    assert_eq!(code, "SESSION_ERROR");

    // Trailing bytes after the call body -> error id 0.
    let mut trailing = body.clone();
    trailing.push(0xaa);
    let reply = raw_call(0x0f, flags, 0, 7, trailing);
    assert_eq!(reply.op, 0x80, "P-BB-21-8: trailing byte");
    assert_eq!(reply.id, 0);
    let (code, _, _) = parse_error_body(&reply.body).expect("error body");
    assert_eq!(code, "SESSION_ERROR");

    // Declared body length > 4 MiB is rejected before allocating the body.
    {
        let mut stream = raw_unix(daemon.socket());
        stream.write_all(b"BKU1").expect("magic");
        let mut header = [0u8; 12];
        header[0] = 0x0f;
        header[1] = 1;
        header[4..8].copy_from_slice(&9u32.to_le_bytes());
        header[8..12].copy_from_slice(&(5u32 * 1024 * 1024).to_le_bytes());
        stream.write_all(&header).expect("header");
        stream.flush().expect("flush");
        let reply = read_bku1_reply(&mut stream).expect("oversize reply");
        assert_eq!(reply.op, 0x80, "P-BB-21-8: oversized declared length");
        assert_eq!(reply.id, 0);
        let (code, _, _) = parse_error_body(&reply.body).expect("error body");
        assert_eq!(code, "SESSION_ERROR");
    }

    // Truncated body + write half-close -> error frame, never a hang.
    {
        let mut stream = raw_unix(daemon.socket());
        stream.write_all(b"BKU1").expect("magic");
        let mut header = [0u8; 12];
        header[0] = 0x0f;
        header[1] = 1;
        header[4..8].copy_from_slice(&10u32.to_le_bytes());
        header[8..12].copy_from_slice(&40u32.to_le_bytes());
        stream.write_all(&header).expect("header");
        stream.write_all(&[0u8; 5]).expect("partial body");
        stream.flush().expect("flush");
        stream
            .shutdown(std::net::Shutdown::Write)
            .expect("half close");
        let reply = read_bku1_reply(&mut stream).expect("truncate reply");
        assert_eq!(reply.op, 0x80, "P-BB-21-8: truncated body");
        assert_eq!(reply.id, 0);
        let (code, _, _) = parse_error_body(&reply.body).expect("error body");
        assert_eq!(code, "SESSION_ERROR");
    }

    // Valid frame with wrong token echoes the request id on 0x80 AUTH_ERROR.
    let (flags, body) = routed_body(Some("bad-token"), &info_body);
    let reply = raw_call(0x0f, flags, 0, 0x22, body);
    assert_eq!(reply.op, 0x80, "P-BB-21-8: wrong token");
    assert_eq!(reply.id, 0x22, "P-BB-21-8: auth error echoes request id");
    let (code, message, _) = parse_error_body(&reply.body).expect("error body");
    assert_eq!(code, "AUTH_ERROR");
    assert!(!message.is_empty());

    // HostCaps 0x1f (shared-library libba_ffi capability probe) answers 0x9f
    // with the 20-byte ABI header on an authenticated empty payload, rejects
    // bad tokens with AUTH_ERROR, and rejects non-empty payloads closed.
    let (flags, body) = routed_body(Some(&token), &[]);
    let reply = raw_call(0x1f, flags, 0, 0x23, body);
    assert_eq!(reply.op, 0x9f, "P-BB-21-8: HostCaps op 0x1f reply op");
    assert_eq!(reply.id, 0x23, "P-BB-21-8: HostCaps echoes request id");
    assert_eq!(reply.body.len(), 20, "P-BB-21-8: HostCaps body is 20 bytes");
    let caps_flags = u32::from_le_bytes(reply.body[0..4].try_into().expect("flags"));
    let abi_version = u32::from_le_bytes(reply.body[4..8].try_into().expect("abi_version"));
    let struct_size = u32::from_le_bytes(reply.body[8..12].try_into().expect("struct_size"));
    let abi_tag = u64::from_le_bytes(reply.body[12..20].try_into().expect("abi_tag"));
    assert_eq!(caps_flags & 1, 1, "P-BB-21-8: HostCaps direct-host flag set");
    assert!(abi_version > 0, "P-BB-21-8: HostCaps abi_version > 0");
    assert!(struct_size > 0, "P-BB-21-8: HostCaps struct_size > 0");
    assert_ne!(abi_tag, 0, "P-BB-21-8: HostCaps abi_tag non-zero");

    let (flags, body) = routed_body(Some("bad-token"), &[]);
    let reply = raw_call(0x1f, flags, 0, 0x24, body);
    assert_eq!(reply.op, 0x80, "P-BB-21-8: HostCaps wrong token");
    assert_eq!(reply.id, 0x24, "P-BB-21-8: HostCaps auth error echoes id");
    let (code, _, _) = parse_error_body(&reply.body).expect("error body");
    assert_eq!(code, "AUTH_ERROR");

    let (flags, body) = routed_body(Some(&token), &[0x01]);
    let reply = raw_call(0x1f, flags, 0, 0x25, body);
    assert_eq!(reply.op, 0x80, "P-BB-21-8: HostCaps non-empty payload");
    assert_eq!(reply.id, 0, "P-BB-21-8: HostCaps malformed id 0");
    let (code, _, _) = parse_error_body(&reply.body).expect("error body");
    assert_eq!(code, "SESSION_ERROR");

    // Reserved bridge opcode 0x1e is rejected closed.
    let (flags, body) = routed_body(Some(&token), &[]);
    let reply = raw_call(0x1e, flags, 0, 0x26, body);
    assert_eq!(reply.op, 0x80, "P-BB-21-8: reserved op 0x1e rejected");
    assert_eq!(reply.id, 0);
    let (code, _, _) = parse_error_body(&reply.body).expect("error body");
    assert_eq!(code, "SESSION_ERROR");

    daemon.finish().expect("P-BB-21-8 M-ALL-3 daemon finish");
}

// ---------------------------------------------------------------------------
// P-BB-21-9: BKU1 scene watch deltas vs legacy JSON
// ---------------------------------------------------------------------------

fn next_delta(stream: &mut UnixStream) -> anyhow::Result<Delta> {
    loop {
        let frame = read_bku1_reply(stream)?;
        match frame.op {
            0x83 => return parse_delta(&frame.body),
            0x81 => continue,
            0x80 => {
                let (code, message, _) = parse_error_body(&frame.body)?;
                anyhow::bail!("watch error {code}: {message}");
            }
            other => anyhow::bail!("unexpected watch reply op {other:#x}"),
        }
    }
}

fn open_bku1_stream(
    socket: &Path,
    op: u8,
    id: u32,
    token: &str,
    payload: &[u8],
) -> anyhow::Result<(UnixStream, Bku1Frame)> {
    let mut stream = raw_unix(socket);
    let (flags, body) = routed_body(Some(token), payload);
    let frame = Bku1Frame {
        op,
        flags,
        reserved: 0,
        id,
        body,
    };
    stream.write_all(b"BKU1")?;
    stream.write_all(&frame.encode())?;
    stream.flush()?;
    let first = read_bku1_reply(&mut stream)?;
    Ok((stream, first))
}

/// P-BB-21-9: BKU1 `0x03 SceneSnapshot`, `0x02 Watch` patch stream (transform-only
/// patch, new mesh once with BLAKE3 match, removed names), `0x05 SetFrame` reply
/// and frame delta, idle `0x81` heartbeat, fresh snapshot + legacy JSON snapshot
/// semantic agreement, and closed watch vocabulary rejection.
#[test]
fn p_bb_21_9_bku1_scene_watch_patches_set_frame_and_legacy_json() {
    let sb = Sandbox::new("t21-watch").expect("sandbox");
    let mut daemon = Daemon::start_in(&sb, DaemonOpts::supervised("watch")).expect("daemon");
    let token = daemon.token().expect("token").to_owned();
    sb.run_blood("watch", WATCH_SCRIPT, &[])
        .expect("build watch scene")
        .assert_ok("P-BB-21-9");

    let mut watch_payload = Bku1Writer::new();
    watch_payload.str("watch");
    watch_payload.u32(20);
    let watch_payload = watch_payload.finish();
    let (mut watch_stream, first) =
        open_bku1_stream(daemon.socket(), 0x02, 0x200, &token, &watch_payload).expect("open watch");
    assert_eq!(first.op, 0x83, "P-BB-21-9: watch first frame");
    assert_eq!(first.id, 0x200);
    let snapshot = parse_delta(&first.body).expect("parse snapshot");
    assert_eq!(
        snapshot.subscription,
        Some(1),
        "P-BB-21-9: subscription starts at 1"
    );
    assert!(snapshot.revision >= 1);
    assert!(snapshot.removed.is_empty());
    assert_eq!(
        snapshot.objects.len(),
        2,
        "P-BB-21-9: BoxA and BallB: {snapshot:?}"
    );
    let mut names: BTreeSet<&str> = BTreeSet::new();
    let mut meshes_by_name: BTreeMap<String, String> = BTreeMap::new();
    for obj in &snapshot.objects {
        let obj_name = obj.name.as_str();
        names.insert(obj_name);
        assert!(obj.visible, "P-BB-21-9: visible flag");
        assert!(
            obj.matrix.is_some(),
            "P-BB-21-9: matrix_world for {obj_name}"
        );
        assert!(
            obj.color.is_some(),
            "P-BB-21-9: material_rgba for {obj_name}"
        );
        assert!(obj.polygons.is_some_and(|p| p > 0), "P-BB-21-9: poly_count");
        let hash = obj.hash.expect("snapshot objects include mesh_hash");
        meshes_by_name.insert(obj.name.clone(), hex_of(&hash));
    }
    assert_eq!(names, BTreeSet::from(["BallB", "BoxA"]));
    let camera = snapshot.camera.expect("active shot camera in snapshot");
    assert_eq!(camera.name, "Camera", "P-BB-21-9: {camera:?}");
    assert!(
        (camera.lens_mm - 50.0).abs() < 1e-3,
        "P-BB-21-9: {camera:?}"
    );
    assert_ne!(camera.flags & 2, 0, "P-BB-21-9: camera is active");
    let kinds: BTreeMap<&str, u8> = snapshot
        .entities
        .iter()
        .map(|e| (e.name.as_str(), e.kind))
        .collect();
    assert_eq!(kinds.get("BoxA"), Some(&0), "P-BB-21-9: BoxA is MESH");
    assert_eq!(kinds.get("BallB"), Some(&0));
    assert!(
        !snapshot.meshes.is_empty(),
        "P-BB-21-9: snapshot carries meshes"
    );
    for mesh in &snapshot.meshes {
        validate_mesh(&mesh.raw, &mesh.hash).expect("snapshot mesh valid");
    }
    let mut seen: BTreeSet<[u8; 32]> = snapshot.meshes.iter().map(|m| m.hash).collect();
    let boxa_hash = meshes_by_name["BoxA"].clone();
    let ball_hash = meshes_by_name["BallB"].clone();
    assert_ne!(boxa_hash, ball_hash);

    // Transform-only edit: patch has only BoxA matrix_world; no mesh re-sent.
    sb.run_blood("watch", MOVE_BOX_SCRIPT, &[])
        .expect("move BoxA")
        .assert_ok("P-BB-21-9");
    let move_delta = next_delta(&mut watch_stream).expect("move delta");
    assert_eq!(move_delta.subscription, Some(2));
    assert_eq!(move_delta.sections & 1, 0, "P-BB-21-9: layout unchanged");
    assert_eq!(move_delta.objects.len(), 1, "P-BB-21-9: one changed object");
    let patch = &move_delta.objects[0];
    assert_eq!(patch.name, "BoxA");
    assert!(
        patch.hash.is_none(),
        "P-BB-21-9: transform patch has no mesh_hash"
    );
    assert!(patch.polygons.is_none());
    assert!(patch.color.is_none());
    let matrix = patch.matrix.expect("transform patch matrix_world");
    let tx = matrix[12];
    assert!((tx - 1.5).abs() < 1e-4, "P-BB-21-9: translation x={tx}");
    assert!(matrix[13].abs() < 1e-4 && matrix[14].abs() < 1e-4);
    assert!(move_delta.meshes.is_empty(), "P-BB-21-9: mesh not resent");
    assert!(move_delta.removed.is_empty());

    // BKU1 0x05 SceneSetFrame on its own connection.
    let mut frame_payload = Bku1Writer::new();
    frame_payload.str("watch");
    frame_payload.i32(3);
    let frame_payload = frame_payload.finish();
    let set_frame =
        bku1_call(daemon.socket(), 0x05, 0x205, Some(&token), &frame_payload).expect("set frame");
    assert_eq!(set_frame.op, 0x85, "P-BB-21-9: SetFrame reply op");
    assert_eq!(set_frame.id, 0x205);
    let mut reader = Bku1Reader::new(&set_frame.body);
    let reply_frame = reader.i32().expect("frame");
    let reply_revision = reader.u64().expect("revision");
    assert_eq!(reader.remaining(), 0);
    assert_eq!(reply_frame, 3, "P-BB-21-9: SetFrame echoes frame");
    assert!(reply_revision >= 1);
    let frame_delta = next_delta(&mut watch_stream).expect("frame delta");
    assert_eq!(frame_delta.subscription, Some(3));
    assert_eq!(frame_delta.frame, 3, "P-BB-21-9: delta reports frame 3");
    assert_eq!(
        frame_delta.revision, reply_revision,
        "P-BB-21-9: revision agrees with SetFrame"
    );
    assert_ne!(frame_delta.sections & 2, 0, "P-BB-21-9: frame section set");
    assert!(frame_delta.objects.is_empty());
    assert!(frame_delta.meshes.is_empty());

    // New box: new mesh payload delivered once with valid BLAKE3 and layout.
    sb.run_blood("watch", ADD_BOX_SCRIPT, &[])
        .expect("add BoxC")
        .assert_ok("P-BB-21-9");
    let add_delta = next_delta(&mut watch_stream).expect("add delta");
    assert_eq!(add_delta.subscription, Some(4));
    assert_eq!(add_delta.objects.len(), 1);
    let patch_c = &add_delta.objects[0];
    assert_eq!(patch_c.name, "BoxC");
    let hash_c = patch_c.hash.expect("BoxC mesh hash");
    assert!(patch_c.polygons.is_some_and(|p| p > 0));
    assert!(
        !add_delta.meshes.is_empty(),
        "P-BB-21-9: new mesh bytes sent"
    );
    for mesh in &add_delta.meshes {
        validate_mesh(&mesh.raw, &mesh.hash).expect("added mesh valid");
        assert!(
            !seen.contains(&mesh.hash),
            "P-BB-21-9: previously sent mesh hash must not be resent"
        );
        seen.insert(mesh.hash);
    }
    assert!(add_delta.meshes.iter().any(|m| m.hash == hash_c));
    assert!(add_delta.removed.is_empty());

    // Delete BallB: removed name, no mesh payload resent.
    sb.run_blood("watch", DELETE_BALL_SCRIPT, &[])
        .expect("delete BallB")
        .assert_ok("P-BB-21-9");
    let del_delta = next_delta(&mut watch_stream).expect("delete delta");
    assert_eq!(del_delta.subscription, Some(5));
    assert!(
        del_delta.removed.iter().any(|n| n == "BallB"),
        "P-BB-21-9: removed names: {:?}",
        del_delta.removed
    );
    assert!(
        del_delta.objects.is_empty(),
        "P-BB-21-9: delete has no object patches"
    );
    assert!(
        del_delta.meshes.is_empty(),
        "P-BB-21-9: delete re-sends no mesh"
    );

    // Idle heartbeat 0x81 with an empty body arrives within ~1s.
    watch_stream
        .set_read_timeout(Some(Duration::from_millis(4000)))
        .expect("heartbeat timeout");
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut heartbeats = 0usize;
    while Instant::now() < deadline {
        match Bku1Frame::read_from(&mut watch_stream) {
            Ok(Some(frame)) if frame.op == 0x81 => {
                assert!(frame.body.is_empty(), "P-BB-21-9: heartbeat body empty");
                heartbeats += 1;
                break;
            }
            Ok(Some(frame)) if frame.op == 0x83 => continue,
            Ok(Some(other)) => {
                let op = other.op;
                panic!("P-BB-21-9: unexpected frame op {op:#x}")
            }
            Ok(None) => panic!("P-BB-21-9: watch stream closed before heartbeat"),
            Err(e) => panic!("P-BB-21-9: no heartbeat before timeout: {e}"),
        }
    }
    assert!(heartbeats >= 1, "P-BB-21-9: must observe a 0x81 heartbeat");
    drop(watch_stream);

    // Fresh BKU1 snapshot after delete: complete state, subscription restarts at 1.
    let snapshot_body = {
        let mut w = Bku1Writer::new();
        w.str("watch");
        w.finish()
    };
    let snap_frame = bku1_call(daemon.socket(), 0x03, 0x206, Some(&token), &snapshot_body)
        .expect("fresh snapshot");
    assert_eq!(snap_frame.op, 0x83);
    let fresh = parse_delta(&snap_frame.body).expect("parse fresh snapshot");
    assert_eq!(fresh.subscription, Some(1));
    assert_eq!(fresh.frame, 3);
    assert!(fresh.removed.is_empty());
    let fresh_names: BTreeSet<&str> = fresh.objects.iter().map(|o| o.name.as_str()).collect();
    assert_eq!(fresh_names, BTreeSet::from(["BoxA", "BoxC"]));
    let mut fresh_hashes: BTreeMap<String, String> = BTreeMap::new();
    for obj in &fresh.objects {
        fresh_hashes.insert(
            obj.name.clone(),
            hex_of(&obj.hash.expect("fresh object mesh hash")),
        );
    }
    assert_eq!(
        fresh_hashes["BoxA"], boxa_hash,
        "P-BB-21-9: BoxA geometry unchanged"
    );
    assert_ne!(fresh_hashes["BoxC"], boxa_hash);
    assert_eq!(
        fresh.meshes.len(),
        2,
        "P-BB-21-9: fresh subscription gets both meshes"
    );
    for mesh in &fresh.meshes {
        validate_mesh(&mesh.raw, &mesh.hash).expect("fresh mesh valid");
    }

    // Legacy JSON scene.snapshot agrees semantically with BKU1 snapshot.
    let (legacy_header, legacy_buffers) = legacy_watch_request(
        daemon.socket(),
        &token,
        "scene.snapshot",
        json!({"session": "watch"}),
    )
    .expect("legacy snapshot");
    assert_eq!(legacy_header["schema"], json!("baku.scene-delta/1"));
    assert_eq!(legacy_header["revision"], json!(1));
    assert_eq!(legacy_header["frame"], json!(3));
    let legacy_objects = legacy_header["objects"].as_array().expect("objects");
    let legacy_names: BTreeSet<&str> = legacy_objects
        .iter()
        .filter_map(|o| o["name"].as_str())
        .collect();
    assert_eq!(
        legacy_names, fresh_names,
        "P-BB-21-9: JSON/BKU1 object names"
    );
    for obj in legacy_objects {
        let name = obj["name"].as_str().expect("name");
        assert_eq!(
            obj["mesh_hash"].as_str(),
            fresh_hashes.get(name).map(String::as_str),
            "P-BB-21-9: JSON/BKU1 mesh hash for {name}"
        );
    }
    let boxa_json = legacy_objects
        .iter()
        .find(|o| o["name"] == json!("BoxA"))
        .expect("BoxA json");
    let boxa_matrix = boxa_json["matrix_world"].as_array().expect("matrix");
    assert!((boxa_matrix[12].as_f64().unwrap() - 1.5).abs() < 1e-4);
    let legacy_meshes = legacy_header["meshes"].as_array().expect("meshes");
    assert_eq!(legacy_meshes.len(), legacy_buffers.len());
    assert_eq!(legacy_meshes.len(), fresh.meshes.len());
    for (descriptor, buffer) in legacy_meshes.iter().zip(&legacy_buffers) {
        let hash =
            decode_hash_hex(descriptor["mesh_hash"].as_str().expect("hex")).expect("decode hash");
        assert_eq!(descriptor["bytes"].as_u64(), Some(buffer.len() as u64));
        validate_mesh(buffer, &hash).expect("legacy mesh matches hash/layout");
    }
    let legacy_camera = &legacy_header["camera"];
    assert_eq!(
        legacy_camera["name"].as_str(),
        Some(camera.name.as_str()),
        "P-BB-21-9: JSON/BKU1 active camera name"
    );
    assert!(
        (legacy_camera["lens_mm"].as_f64().unwrap() - f64::from(camera.lens_mm)).abs() < 1e-3,
        "P-BB-21-9: JSON/BKU1 camera lens"
    );

    // Closed watch vocabulary: unknown field, invalid interval, invalid samples.
    for (cmd, params, label) in [
        (
            "scene.snapshot",
            json!({"session": "watch", "code": "baku.run"}),
            "unknown field",
        ),
        (
            "session.watch",
            json!({"session": "watch", "interval_ms": 4}),
            "interval 4",
        ),
        (
            "scene.preview",
            json!({"session": "watch", "samples": 17}),
            "samples 17",
        ),
        ("session.list", json!({"path": "/"}), "list with path"),
    ] {
        let (header, _) = legacy_watch_request(daemon.socket(), &token, cmd, params)
            .unwrap_or_else(|e| panic!("P-BB-21-9: {label} transport: {e}"));
        assert!(
            header.get("error").and_then(Value::as_str).is_some(),
            "P-BB-21-9: {label} must be rejected on the closed watch vocabulary: {header}"
        );
    }

    daemon.finish().expect("P-BB-21-9 M-ALL-3 daemon finish");
}

// ---------------------------------------------------------------------------
// P-BB-21-10: session observe CLI (list/watch/preview/list stale broker)
// ---------------------------------------------------------------------------

/// P-BB-21-10: `ba session list --json` shape/pid and flag parsing, local list
/// survives a stale broker watch socket while `--peer` fails, `session watch
/// --once --format json|binary` emit matching deltas with raw BLAKE3 mesh buffers,
/// invalid session/interval/samples are validation errors, and preview requires
/// peer/out with samples in range.
#[test]
fn p_bb_21_10_session_watch_cli_list_and_formats() {
    let sb = Sandbox::new("t21-cli-watch").expect("sandbox");

    // Empty local list works without a running daemon.
    let empty = sb
        .ba(&["session", "list", "--json"])
        .expect("empty session list");
    empty.assert_ok("P-BB-21-10");
    let ev = empty.json().expect("empty list json");
    assert_eq!(ev["sessions"], json!([]), "P-BB-21-10: {ev}");
    assert_eq!(ev["entries"], json!([]));

    let mut daemon = Daemon::start_in(&sb, DaemonOpts::supervised("cliob")).expect("daemon");
    let pid = daemon.pid();
    sb.ba_json(
        "cliob",
        "session.reset",
        &json!({"width": 32, "height": 24, "samples": 1}),
    )
    .expect("reset")
    .assert_ok("P-BB-21-10");
    let box_script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("WatchBox", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.0)?
}
"#;
    sb.run_blood("cliob", box_script, &[])
        .expect("build box")
        .assert_ok("P-BB-21-10");

    // session list with running session: shape, state, pid; --json does not consume --pretty.
    let listed = sb
        .ba(&["session", "list", "--json", "--pretty"])
        .expect("session list pretty");
    listed.assert_ok("P-BB-21-10");
    let listed_stdout = listed.stdout.as_str();
    assert!(
        listed_stdout.contains('\n'),
        "P-BB-21-10: --pretty must not be consumed as a value: {listed_stdout}"
    );
    let lv = listed.json().expect("listed json");
    let sessions: Vec<&str> = lv["sessions"]
        .as_array()
        .expect("sessions")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert_eq!(sessions, vec!["cliob"], "P-BB-21-10: {lv}");
    let entry = lv["entries"]
        .as_array()
        .expect("entries")
        .iter()
        .find(|e| e["session"] == json!("cliob"))
        .expect("cliob entry");
    assert_eq!(entry["state"], json!("running"));
    assert_eq!(
        entry["pid"],
        json!(pid),
        "P-BB-21-10: list pid matches lock holder"
    );

    // Stale broker watch socket: local list still works, --peer fails.
    let farm = sb.runtime_dir.join("farm");
    fs::create_dir_all(&farm).expect("farm dir");
    let stale = farm.join("watch.sock");
    {
        let listener = UnixListener::bind(&stale).expect("bind stale watch socket");
        drop(listener);
    }
    assert!(stale.exists(), "P-BB-21-10: stale socket file left behind");
    let local = sb
        .ba(&["session", "list", "--json"])
        .expect("local list with stale broker");
    local.assert_ok("P-BB-21-10");
    assert_eq!(
        local.json().expect("local json")["sessions"],
        json!(["cliob"])
    );
    let peer = sb
        .ba(&["session", "list", "--peer", "ghost", "--json"])
        .expect("peer list");
    peer.assert_err("P-BB-21-10");
    let peer_summary = peer.summary();
    assert_eq!(
        peer.err_code().as_deref(),
        Some("VALIDATION_ERROR"),
        "P-BB-21-10: --peer without broker: {peer_summary}"
    );
    let peer_list = sb
        .ba(&["session.list", "--peer", "ghost"])
        .expect("session.list peer");
    peer_list.assert_err("P-BB-21-10");
    assert_eq!(peer_list.err_code().as_deref(), Some("VALIDATION_ERROR"));

    // Watch once --format json: schema, objects, base64 meshes matching BLAKE3/layout.
    let json_out = sb
        .ba(&["session", "watch", "cliob", "--once", "--format", "json"])
        .expect("watch json");
    json_out.assert_ok("P-BB-21-10");
    let header = json_out.json().expect("watch json header");
    assert_eq!(header["schema"], json!("baku.scene-delta/1"));
    assert_eq!(header["revision"], json!(1), "P-BB-21-10: {header}");
    // A fresh scene root starts on frame 1 (ba-scene-graph default).
    assert_eq!(header["frame"], json!(1), "P-BB-21-10: {header}");
    let objects = header["objects"].as_array().expect("objects");
    assert_eq!(objects.len(), 1, "P-BB-21-10: {header}");
    assert_eq!(objects[0]["name"], json!("WatchBox"));
    let json_meshes = header["meshes"].as_array().expect("json meshes");
    assert!(!json_meshes.is_empty());
    let mut json_raw: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    for mesh in json_meshes {
        let hash_text = mesh["mesh_hash"].as_str().expect("mesh_hash");
        let b64 = mesh["base64"].as_str().expect("json mesh base64");
        let raw = base64::engine::general_purpose::STANDARD
            .decode(b64)
            .expect("decode mesh base64");
        assert_eq!(mesh["bytes"].as_u64(), Some(raw.len() as u64));
        let expected = decode_hash_hex(hash_text).expect("hash hex");
        validate_mesh(&raw, &expected).expect("json mesh layout/hash");
        json_raw.insert(hash_text.to_owned(), raw);
    }
    assert_eq!(
        objects[0]["mesh_hash"].as_str(),
        Some(mesh_hash_of(&json_meshes[0]))
    );

    // Watch once binary format: 4-byte BE header + raw buffers in descriptor order.
    let bin_out = sb
        .ba(&["session", "watch", "cliob", "--once"])
        .expect("watch binary");
    bin_out.assert_ok("P-BB-21-10");
    let bytes = &bin_out.stdout_bytes;
    assert!(bytes.len() > 4, "P-BB-21-10: binary watch output");
    let env_len = u32::from_be_bytes(bytes[0..4].try_into().expect("len")) as usize;
    assert!(env_len > 0 && 4 + env_len <= bytes.len());
    let bin_header: Value =
        serde_json::from_slice(&bytes[4..4 + env_len]).expect("binary header json");
    assert_eq!(bin_header["schema"], json!("baku.scene-delta/1"));
    assert_eq!(bin_header["revision"], json!(1));
    assert_eq!(bin_header["frame"], json!(1), "P-BB-21-10: {bin_header}");
    let bin_objects = bin_header["objects"].as_array().expect("objects");
    assert_eq!(bin_objects.len(), 1);
    assert_eq!(bin_objects[0]["name"], json!("WatchBox"));
    let bin_meshes = bin_header["meshes"].as_array().expect("meshes");
    assert_eq!(bin_meshes.len(), json_meshes.len());
    let mut offset = 4 + env_len;
    for mesh in bin_meshes {
        assert!(
            mesh.get("base64").is_none(),
            "P-BB-21-10: binary header carries no base64"
        );
        let n = mesh["bytes"].as_u64().expect("bytes") as usize;
        assert!(offset + n <= bytes.len(), "P-BB-21-10: buffer bounds");
        let raw = &bytes[offset..offset + n];
        offset += n;
        let hash_text = mesh["mesh_hash"].as_str().expect("mesh_hash");
        let expected = decode_hash_hex(hash_text).expect("hash hex");
        validate_mesh(raw, &expected).expect("binary mesh layout/hash");
        assert_eq!(
            json_raw.get(hash_text).map(Vec::as_slice),
            Some(raw),
            "P-BB-21-10: JSON and binary buffer bytes agree for {hash_text}"
        );
    }
    assert_eq!(
        offset,
        bytes.len(),
        "P-BB-21-10: no trailing bytes after buffers"
    );

    // Validation errors: invalid session id, invalid interval, invalid samples/preview.
    let bad_session = sb
        .ba(&["session", "watch", "../bad", "--once"])
        .expect("bad session watch");
    bad_session.assert_exit("P-BB-21-10", 2);
    assert_eq!(bad_session.err_code().as_deref(), Some("VALIDATION_ERROR"));

    let bad_interval = sb
        .ba(&["session", "watch", "cliob", "--once", "--interval-ms", "4"])
        .expect("bad interval");
    bad_interval.assert_exit("P-BB-21-10", 2);
    assert_eq!(bad_interval.err_code().as_deref(), Some("VALIDATION_ERROR"));

    let png = sb.path("preview.png");
    let png_s = png.to_string_lossy().into_owned();
    let no_peer = sb
        .ba(&["session", "preview", "cliob", "--out", &png_s])
        .expect("preview without peer");
    no_peer.assert_exit("P-BB-21-10", 2);
    assert_eq!(no_peer.err_code().as_deref(), Some("VALIDATION_ERROR"));
    let bad_samples = sb
        .ba(&[
            "session",
            "preview",
            "cliob",
            "--peer",
            "ghost",
            "--samples",
            "17",
            "--out",
            &png_s,
        ])
        .expect("preview bad samples");
    bad_samples.assert_exit("P-BB-21-10", 2);
    assert_eq!(bad_samples.err_code().as_deref(), Some("VALIDATION_ERROR"));
    let missing_broker = sb
        .ba(&[
            "session",
            "preview",
            "cliob",
            "--peer",
            "ghost",
            "--samples",
            "4",
            "--out",
            &png_s,
        ])
        .expect("preview without broker");
    missing_broker.assert_err("P-BB-21-10");
    assert!(
        !png.exists(),
        "P-BB-21-10: failed preview must not write PNG"
    );

    // Reject --socket/--session globals on observe commands.
    let rejected = sb
        .ba(&["--session", "cliob", "session", "watch", "cliob", "--once"])
        .expect("observe with --session");
    rejected.assert_exit("P-BB-21-10", 2);
    assert_eq!(rejected.err_code().as_deref(), Some("VALIDATION_ERROR"));

    daemon.finish().expect("P-BB-21-10 M-ALL-3 daemon finish");
}

// ---------------------------------------------------------------------------
// P-BB-21-12: BKU2 wire Hello credit and Ephemeral kind parity
// ---------------------------------------------------------------------------

/// P-BB-21-12: raw BKU2 handshake pins frame_kind 1 Hello with proto 2, exact
/// schema hash and 16 MiB credit; Control::Credit refills; client Ephemeral
/// ExtState(5)/ExtOverlay(6) keep the session alive for a matching Action Reply,
/// while client FarmWatchDelta(3)/LogTail(4) make the daemon close the socket;
/// the standalone baku_client wire-constants Blood test passes on a copied SDK.
#[test]
fn p_bb_21_12_bku2_wire_credit_and_ephemeral_kinds() {
    let sb = Sandbox::new("t21-bku2-wire").expect("sandbox");
    let mut daemon =
        Daemon::start_in(&sb, DaemonOpts::supervised("bku2")).expect("bku2 daemon");
    let token = daemon.token().expect("bku2 token").to_owned();

    let mut stream = bku2_handshake(daemon.socket(), &token).expect("BKU2 handshake");
    bku2_send_credit(&mut stream, 4_194_304).expect("BKU2 credit refill");

    let ext_state_meta = bku2_meta_pair("ActorA", "state.v2");
    bku2_send_ephemeral(&mut stream, 5, 9, &ext_state_meta, &[5, 6, 7, 8])
        .expect("BKU2 ExtState ephemeral");
    let ext_overlay_meta = bku2_meta_pair("ov.main", "ActorA");
    bku2_send_ephemeral(&mut stream, 6, 3, &ext_overlay_meta, &[1, 2, 3, 4])
        .expect("BKU2 ExtOverlay ephemeral");

    let seq = 42u64;
    bku2_send_ext_v2_list(&mut stream, seq).expect("BKU2 ExtV2List action");
    let reply_seq = bku2_read_reply_seq(&mut stream).expect("BKU2 Reply for ExtV2List");
    assert_eq!(
        reply_seq, seq,
        "P-BB-21-12: daemon must stay connected and reply to the Action seq"
    );
    drop(stream);

    bku2_expect_close_after_ephemeral(daemon.socket(), &token, 3, 6);
    bku2_expect_close_after_ephemeral(daemon.socket(), &token, 4, 8);

    daemon
        .finish()
        .expect("P-BB-21-12 M-ALL-3 daemon finish");

    if sb.bins.blood.is_some()
        && let Some(sdk) = sb.bins.blood_sdk.as_deref()
    {
        let blood = require_blood("P-BB-21-12");
        let src = sdk.join("baku_client");
        assert!(
            src.is_dir(),
            "P-BB-21-12: baku_client SDK directory missing: {}",
            src.display()
        );
        let probe = sb.path("baku_client_probe");
        copy_dir_files(&src, &probe).expect("P-BB-21-12: copy baku_client probe");
        let db = sb.path("bc_db");
        fs::create_dir_all(&db).expect("P-BB-21-12: bc_db");
        let mut cmd = sb.command(&blood);
        cmd.current_dir(&probe);
        cmd.arg("--no-color")
            .arg("--db")
            .arg(&db)
            .arg("test")
            .arg("--engine")
            .arg("native")
            .arg("-k")
            .arg("BKU2 wire constants");
        let out = run_command(cmd, None, Duration::from_secs(180))
            .expect("P-BB-21-12: run baku_client Blood test");
        assert!(
            out.success(),
            "P-BB-21-12: baku_client wire constants Blood test failed: {}",
            out.summary()
        );
    }
}

fn mesh_hash_of(mesh: &Value) -> &str {
    mesh["mesh_hash"].as_str().unwrap_or("")
}

// ---------------------------------------------------------------------------
// PBT properties (shrinkable, real runtime calls + independent oracles)
// ---------------------------------------------------------------------------

/// P-BB-21-1 (property): stateless MCP request validation oracle over generated
/// request envelopes (method, id kind, jsonrpc, modern metadata, progressToken).
/// Every request goes to a real `ba mcp` and must answer with the exact JSON-RPC
/// code/id/data and resultType that an independent model of the protocol predicts.
#[test]
fn p_bb_21_prop_mcp_modern_metadata_oracle() {
    let sb = Sandbox::new("t21-pbt-mcp").expect("sandbox");
    let mut client = start_mcp(&sb, &["--session", "pbt"], &[("BAKU_MCP_AUTOSTART", "0")]);
    // Select the modern era once with a valid tools/list.
    let initial = modern_request(&mut client, "tools/list", json!({}));
    assert!(initial.get("error").is_none(), "P-BB-21-1: {initial}");
    let mut runs = 0usize;
    bb_property(
        "P-BB-21-1",
        24,
        gens::tuple((
            gens::u8_range(0..=3),
            gens::u8_range(0..=3),
            gens::bool(),
            gens::bool(),
            gens::u8_range(0..=3),
            gens::bool(),
            gens::bool(),
        )),
        |_cx, (method_idx, id_idx, jsonrpc_ok, has_meta, version_idx, caps, bad_progress)| {
            let method =
                ["ping", "tools/list", "tools/call", "bogus/method"][usize::from(method_idx)];
            let id_value = match id_idx {
                0 => json!(42),
                1 => json!("id-abc"),
                2 => json!(null),
                _ => json!([1]),
            };
            let id_valid = id_idx <= 1;
            let version = ["2026-07-28", "2024-11-05", "2099-01-01", ""][usize::from(version_idx)];
            let mut params = if method == "tools/call" {
                json!({"name": "ba_guide", "arguments": {"topic": "list"}})
            } else {
                json!({})
            };
            if has_meta || bad_progress {
                let mut meta = json!({
                    "io.modelcontextprotocol/clientInfo": {"name": "pbt", "version": "1"}
                });
                if has_meta {
                    meta["io.modelcontextprotocol/protocolVersion"] = json!(version);
                    if caps {
                        meta["io.modelcontextprotocol/clientCapabilities"] = json!({});
                    }
                }
                if bad_progress {
                    meta["progressToken"] = json!({"not": "an id"});
                }
                params["_meta"] = meta;
            }
            let line = json!({
                "jsonrpc": if jsonrpc_ok { "2.0" } else { "1.0" },
                "method": method,
                "id": id_value,
                "params": params
            });
            if let Err(e) = client.send_raw_line(&line.to_string()) {
                prop_assert!(false, "send failed: {e}");
                return;
            }
            let resp = match client.recv_json() {
                Ok(v) => v,
                Err(e) => {
                    prop_assert!(false, "no response to {line}: {e}");
                    return;
                }
            };
            let expected_id = if id_valid {
                id_value.clone()
            } else {
                json!(null)
            };
            // Independent oracle of prepare(): ordered checks.
            let expected: Result<(), i64> = if !id_valid || !jsonrpc_ok {
                Err(-32600)
            } else if bad_progress || !has_meta {
                Err(-32602)
            } else if version != "2026-07-28" {
                Err(-32022)
            } else if !caps {
                Err(-32602)
            } else if method == "bogus/method" {
                Err(-32601)
            } else {
                Ok(())
            };
            prop_assert_eq!(resp["jsonrpc"].as_str(), Some("2.0"));
            match expected {
                Err(code) => {
                    prop_assert!(
                        resp.get("result").is_none(),
                        "error must not have result: {resp}"
                    );
                    prop_assert_eq!(resp["error"]["code"].as_i64(), Some(code), "line {line}");
                    prop_assert_eq!(&resp["id"], &expected_id, "error id for {line}");
                    if code == -32022 {
                        prop_assert_eq!(resp["error"]["data"]["requested"].as_str(), Some(version));
                        prop_assert!(
                            resp["error"]["data"]["supported"]
                                .as_array()
                                .is_some_and(|a| a.iter().any(|v| v == "2026-07-28")),
                            "supported list: {resp}"
                        );
                    }
                }
                Ok(()) => {
                    prop_assert!(
                        resp.get("error").is_none(),
                        "unexpected error for {line}: {resp}"
                    );
                    prop_assert_eq!(&resp["id"], &id_value);
                    prop_assert_eq!(resp["result"]["resultType"].as_str(), Some("complete"));
                    if method == "tools/list" {
                        prop_assert_eq!(resp["result"]["tools"].as_array().map(Vec::len), Some(4));
                    } else if method == "tools/call" {
                        prop_assert_eq!(resp["result"]["isError"].as_bool(), Some(false));
                    }
                }
            }
            runs += 1;
        },
    )
    .check();
    assert!(runs >= 1, "P-BB-21-1: property executed");
    let exit = client.close(Duration::from_secs(15)).expect("close");
    assert_eq!(exit, Some(0));
}

/// P-BB-21-7 (property): generated BKU1 SessionInfo requests (flags 0/1/2,
/// reserved 0/1, op 0x0f/unknown, ids incl. 0, digest flag, right/wrong token)
/// against a real daemon: the frame op, echoed id and AUTH_ERROR/success shape
/// match an independent decode oracle.
#[test]
fn p_bb_21_prop_bku1_request_auth_and_digest_oracle() {
    let sb = Sandbox::new("t21-pbt-bku1").expect("sandbox");
    let mut daemon = Daemon::start_in(&sb, DaemonOpts::supervised("pbt")).expect("daemon");
    let token = daemon.token().expect("token").to_owned();
    let pid = daemon.pid();
    bb_property(
        "P-BB-21-7",
        24,
        gens::tuple((
            gens::u8_range(0..=2),
            gens::u8_range(0..=1),
            gens::u8_range(0..=2),
            gens::u8_range(0..=3),
            gens::bool(),
            gens::bool(),
        )),
        |_cx, (flags, reserved, op_kind, id, want_digest, token_ok)| {
            let op = [0x0f, 0x7e, 0x80][usize::from(op_kind)];
            let call_body = session_info_body("pbt", want_digest, None);
            let body = match flags {
                1 => {
                    let tok = if token_ok {
                        token.as_str()
                    } else {
                        "wrong-token"
                    };
                    let mut w = Bku1Writer::new();
                    w.str(tok);
                    w.raw(&call_body);
                    w.finish()
                }
                2 => {
                    let mut w = Bku1Writer::new();
                    w.str("local");
                    w.raw(&call_body);
                    w.finish()
                }
                _ => call_body,
            };
            let mut stream = raw_unix(daemon.socket());
            if let Err(e) = stream.write_all(b"BKU1") {
                prop_assert!(false, "magic write failed: {e}");
                return;
            }
            let frame = Bku1Frame {
                op,
                flags,
                reserved: u16::from(reserved),
                id: u32::from(id),
                body,
            };
            if let Err(e) = stream
                .write_all(&frame.encode())
                .and_then(|()| stream.flush())
            {
                prop_assert!(false, "frame write failed: {e}");
                return;
            }
            let reply = match read_bku1_reply(&mut stream) {
                Ok(r) => r,
                Err(e) => {
                    prop_assert!(false, "no reply: {e}");
                    return;
                }
            };
            prop_assert_eq!(reply.flags, 0);
            prop_assert_eq!(reply.reserved, 0);
            if reserved != 0 || op != 0x0f {
                prop_assert_eq!(reply.op, 0x80, "malformed header/op reply");
                prop_assert_eq!(reply.id, 0, "pre-request error id must be 0");
                let (code, msg, _) = parse_error_body(&reply.body).expect("error body");
                prop_assert!(!code.is_empty() && !msg.is_empty());
                return;
            }
            let auth_ok = flags == 1 && token_ok;
            if !auth_ok {
                prop_assert_eq!(
                    reply.op,
                    0x80,
                    "auth error op for flags={flags} token_ok={token_ok}"
                );
                prop_assert_eq!(reply.id, u32::from(id), "auth error echoes id");
                let (code, msg, _) = parse_error_body(&reply.body).expect("error body");
                prop_assert_eq!(code.as_str(), "AUTH_ERROR");
                prop_assert!(!msg.is_empty());
                return;
            }
            prop_assert_eq!(reply.op, 0x8f, "SessionInfo reply op");
            prop_assert_eq!(reply.id, u32::from(id), "SessionInfo echoes id");
            let info = match parse_session_info(&reply.body) {
                Ok(i) => i,
                Err(e) => {
                    prop_assert!(false, "parse session info: {e}");
                    return;
                }
            };
            prop_assert_eq!(info.session_id.as_str(), "pbt");
            prop_assert_eq!(info.pid, pid);
            prop_assert_eq!(
                info.sequence_digest.is_some(),
                want_digest,
                "digest presence"
            );
            if let Some(digest) = &info.sequence_digest {
                prop_assert!(digest.bytes().all(|b| b.is_ascii_hexdigit()) && !digest.is_empty());
            }
        },
    )
    .check();
    daemon.finish().expect("P-BB-21-7 M-ALL-3 daemon finish");
}

/// P-BB-21-9 (property): generated frame values via BKU1 `0x05 SetFrame` are
/// echoed, advance the scene revision monotonically, and appear identically in a
/// fresh BKU1 snapshot and a legacy JSON scene.snapshot.
#[test]
fn p_bb_21_prop_bku1_set_frame_snapshot_oracle() {
    let sb = Sandbox::new("t21-pbt-frame").expect("sandbox");
    let mut daemon = Daemon::start_in(&sb, DaemonOpts::supervised("pbtf")).expect("daemon");
    let token = daemon.token().expect("token").to_owned();
    let mut last_revision = 0u64;
    bb_property(
        "P-BB-21-9",
        10,
        gens::one_of([
            gens::i32_range(-40..=40),
            gens::constant(-1_048_574i32),
            gens::constant(1_048_574i32),
            gens::constant(0i32),
        ]),
        |_cx, frame_value| {
            let mut payload = Bku1Writer::new();
            payload.str("pbtf");
            payload.i32(frame_value);
            let payload = payload.finish();
            let reply = match bku1_call(daemon.socket(), 0x05, 0x300, Some(&token), &payload) {
                Ok(r) => r,
                Err(e) => {
                    prop_assert!(false, "SetFrame transport: {e}");
                    return;
                }
            };
            prop_assert_eq!(reply.op, 0x85, "SetFrame reply op");
            let mut r = Bku1Reader::new(&reply.body);
            let echoed = r.i32().expect("echoed frame");
            let revision = r.u64().expect("revision");
            prop_assert_eq!(echoed, frame_value, "SetFrame echoes frame");
            prop_assert!(
                revision > last_revision,
                "revision must increase: {revision} > {last_revision}"
            );
            last_revision = revision;

            let snapshot_body = {
                let mut w = Bku1Writer::new();
                w.str("pbtf");
                w.finish()
            };
            let snap_frame =
                match bku1_call(daemon.socket(), 0x03, 0x301, Some(&token), &snapshot_body) {
                    Ok(f) => f,
                    Err(e) => {
                        prop_assert!(false, "snapshot transport: {e}");
                        return;
                    }
                };
            prop_assert_eq!(snap_frame.op, 0x83, "snapshot reply op");
            let delta = match parse_delta(&snap_frame.body) {
                Ok(d) => d,
                Err(e) => {
                    prop_assert!(false, "snapshot parse: {e}");
                    return;
                }
            };
            prop_assert_eq!(delta.frame, frame_value, "snapshot frame");
            prop_assert_eq!(
                delta.revision,
                revision,
                "snapshot revision matches SetFrame"
            );
            prop_assert_eq!(
                delta.subscription,
                Some(1),
                "fresh subscription starts at 1"
            );
            prop_assert_ne!(delta.sections & 2, 0, "frame section present");

            let (header, _) = match legacy_watch_request(
                daemon.socket(),
                &token,
                "scene.snapshot",
                json!({"session": "pbtf"}),
            ) {
                Ok(h) => h,
                Err(e) => {
                    prop_assert!(false, "legacy snapshot: {e}");
                    return;
                }
            };
            prop_assert_eq!(header["frame"].as_i64(), Some(i64::from(frame_value)));
            prop_assert_eq!(header["schema"].as_str(), Some("baku.scene-delta/1"));
        },
    )
    .check();
    daemon.finish().expect("P-BB-21-9 M-ALL-3 daemon finish");
}

/// P-BB-21-4 (property): compact `ba_status read` path confinement oracle over
/// generated relative paths against a real `ba mcp`; allowed paths return exact
/// file text, denied paths return PERMISSION_DENIED, missing allowed files IO_ERROR.
#[test]
fn p_bb_21_prop_mcp_path_confinement_oracle() {
    let sb = Sandbox::new("t21-pbt-paths").expect("sandbox");
    let root = sb.work_dir.clone();
    let root_s = root.to_string_lossy().into_owned();
    sb.write_file("inside.txt", b"alpha\n").expect("inside");
    sb.write_file("sub/inner.txt", b"beta\n").expect("inner");
    let outside = sb.root.join("outside");
    fs::create_dir_all(&outside).expect("outside");
    fs::write(outside.join("outside.txt"), b"secret\n").expect("outside file");
    symlink(outside.join("outside.txt"), sb.path("escape.txt")).expect("symlink");
    let mut client = start_mcp(&sb, &[], &[("BAKU_MCP_AUTOSTART", "0")]);
    client.initialize().expect("initialize");
    let canonical_root = fs::canonicalize(&root).expect("canonical root");

    let fixed_paths = gens::constant_from([
        "inside.txt".to_string(),
        "sub/inner.txt".to_string(),
        "./inside.txt".to_string(),
        "sub/../inside.txt".to_string(),
        "missing.txt".to_string(),
        "../outside/outside.txt".to_string(),
        "escape.txt".to_string(),
        "sub/../../outside/outside.txt".to_string(),
    ]);
    bb_property(
        "P-BB-21-4",
        28,
        gens::one_of([fixed_paths, gens::alphanumeric().min_len(1).max_len(6)]),
        |_cx, rel| {
            // Independent confinement oracle mirroring the published contract.
            let expected: std::result::Result<Option<String>, &'static str> = (|| {
                let candidate = if Path::new(&rel).is_absolute() {
                    PathBuf::from(&rel)
                } else {
                    canonical_root.join(&rel)
                };
                let Some(parent) = candidate.parent() else {
                    return Err("PERMISSION_DENIED");
                };
                let Ok(canon_parent) = fs::canonicalize(parent) else {
                    return Err("PERMISSION_DENIED");
                };
                if !canon_parent.starts_with(&canonical_root) {
                    return Err("PERMISSION_DENIED");
                }
                let Some(file_name) = candidate.file_name() else {
                    return Err("PERMISSION_DENIED");
                };
                let resolved = canon_parent.join(file_name);
                match fs::symlink_metadata(&resolved) {
                    Ok(_) => {
                        let Ok(target) = fs::canonicalize(&resolved) else {
                            return Err("PERMISSION_DENIED");
                        };
                        if !target.starts_with(&canonical_root) {
                            return Err("PERMISSION_DENIED");
                        }
                        match fs::read_to_string(&target) {
                            Ok(text) => Ok(Some(text)),
                            Err(_) => Err("IO_ERROR"),
                        }
                    }
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {
                        match fs::read_to_string(&resolved) {
                            Ok(text) => Ok(Some(text)),
                            Err(_) => Err("IO_ERROR"),
                        }
                    }
                    Err(_) => Err("PERMISSION_DENIED"),
                }
            })();
            let res = mcp_tool_raw(
                &mut client,
                "ba_status",
                json!({"action": "read", "root": root_s, "path": rel}),
            );
            match expected {
                Ok(Some(text)) => {
                    prop_assert_eq!(
                        res["isError"].as_bool(),
                        Some(false),
                        "expected success for {rel:?}: {res}"
                    );
                    prop_assert_eq!(compact_text(&res), text.as_str(), "file text for {rel:?}");
                }
                Ok(None) => {
                    prop_assert_eq!(res["isError"].as_bool(), Some(false));
                }
                Err(code) => {
                    prop_assert_eq!(
                        res["isError"].as_bool(),
                        Some(true),
                        "expected {code} for {rel:?}: {res}"
                    );
                    let parsed = compact_json(&res);
                    prop_assert_eq!(
                        parsed["error"]["code"].as_str(),
                        Some(code),
                        "error code for {rel:?}: {res}"
                    );
                }
            }
        },
    )
    .check();
    let exit = client.close(Duration::from_secs(15)).expect("close");
    assert_eq!(exit, Some(0));
}

// ---------------------------------------------------------------------------
// GPU: BKU1 Cycles RenderFrame on a GPU-capable daemon
// ---------------------------------------------------------------------------

/// P-BB-21-7 (GPU): BKU1 RenderFrame with Cycles on the GPU writes a 16x16 PNG
/// whose oracle dimensions match the receipt.
#[test]
#[ignore = "gpu"]
fn gpu_bb_21_bku1_cycles_render_frame() {
    require_gpu("P-BB-21-7");
    let sb = Sandbox::new_gpu("t21-gpu").expect("gpu sandbox");
    let mut daemon =
        Daemon::start_in(&sb, DaemonOpts::supervised("gpucy").gpu(true)).expect("gpu daemon");
    let token = daemon.token().expect("token").to_owned();
    sb.ba_json(
        "gpucy",
        "session.reset",
        &json!({"width": 16, "height": 16, "samples": 1}),
    )
    .expect("reset")
    .assert_ok("P-BB-21-7");
    sb.run_blood("gpucy", SCENE_SCRIPT, &[])
        .expect("scene")
        .assert_ok("P-BB-21-7");
    let png = sb.path("gpu.png");
    let png_s = png.to_string_lossy().into_owned();
    let spec = RenderFrameSpec {
        session: "gpucy",
        frame: 0,
        width: 16,
        height: 16,
        percentage: 100,
        samples: 1,
        engine: 0,
        device: 2,
        file_format: 0,
        film_transparent: false,
        camera: None,
        scene: None,
        passes: &[],
        path: Some(&png_s),
        use_cache: false,
    };
    let frame = bku1_call(
        daemon.socket(),
        0x10,
        0x331,
        Some(&token),
        &render_frame_payload(&spec),
    )
    .expect("cycles render frame");
    assert_eq!(frame.op, 0x90, "P-BB-21-7: GPU Cycles RenderFrame reply");
    assert_eq!(frame.id, 0x331);
    let receipt = parse_render_frame(&frame.body).expect("parse receipt");
    assert_eq!(receipt.path, png_s);
    assert_eq!((receipt.width, receipt.height), (16, 16));
    assert_eq!(receipt.file_format, 0);
    let stats = read_image(&png).expect("read GPU Cycles PNG");
    assert_eq!((stats.width, stats.height), (16, 16));
    assert!(
        stats.mean_luma > 0.0,
        "P-BB-21-7: GPU render must not be black"
    );
    daemon.finish().expect("P-BB-21-7 M-ALL-3 GPU daemon");
}
