//! T02: Daemon lifecycle, idle shutdown, signals, crash recovery, framing and socket hygiene.
//!
//! Every test drives the real `ba` and `ba-daemon` binaries from `BA_TEAR_BIN_DIR`
//! across external boundaries only: subprocess argv/env/exit codes, raw Unix sockets with
//! the v6 length-prefixed JSON framing, filesystem layout and locks. Zero internal crate
//! imports.
//!
//! Property coverage:
//! - P-BB-02-1: v6 framing codec, cuts, limits, malformed bodies, parse errors.
//! - P-BB-02-2: envelopes, protocol gating, token auth, error codes, keepalive skipping.
//! - P-BB-02-3: token auth modes (--token, --token "", BAKU_TOKEN env, supervisor hygiene).
//! - P-BB-02-4: READY/boot stages, CLI flags, exit codes, job retention cap.
//! - P-BB-02-5: runtime layout, permissions, session id grammar, hashed long sockets.
//! - P-BB-02-6: life lock, SIGKILL/stale recovery, snapshot restore, fresh crash recovery.
//! - P-BB-02-7: idle shutdown window, probe neutrality, work reset, 0/--no-idle.
//! - P-BB-02-8: clean shutdown M-ALL-3 leaks, scratch hygiene, BAMESH01 scratch artifact.
//! - P-BB-02-9: validate-before-queue, FIFO, concurrency, slowloris, peer EOF cancel-wait.
//! - P-BB-02-10: concurrent clients and open idle connections never wedge the daemon.
//! - P-BB-02-11: mesh.from_buffers geometry and BAMESH01 binary mesh codec invariants.
//! - P-BB-02-12: config file/socket persistence, merge-only-named-keys, live reload.
//! - P-BB-02-14: SIGTERM exit behavior, lock release, clean restart after signal.
//! - P-BB-02-15 (GPU): idle shutdown releases a GPU-capable daemon cleanly.
#![cfg(unix)]

use ba_tear_bb::locks::{
    MAX_SOCKET_PATH_BYTES, fnv1a64, is_flock_held, life_lock_path, lock_holder_pid, process_alive,
    session_record_path, socket_path_for, wait_lock_gone,
};
use ba_tear_bb::oracles::{read_bamesh, write_bamesh};
use ba_tear_bb::{
    Client, Daemon, DaemonOpts, ErrorCode, MAX_FRAME_BYTES, PROTOCOL_VERSION, Sandbox, SandboxOpts,
    SessionRecord, bb_property, check_error, read_frame, require_gpu, run_command, wait_path_gone,
    wait_until, wait_until_some, write_frame,
};
use serde_json::{Value, json};
use std::fs::{self, File};
use std::io::{self, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, ExitStatus, Stdio};
use std::time::{Duration, Instant};
use tear_pbt::prelude::*;

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

fn mode(path: &Path) -> u32 {
    fs::metadata(path).expect("metadata").permissions().mode() & 0o777
}

fn pause(millis: u64) {
    let _ = wait_until(
        Duration::from_millis(millis),
        Duration::from_millis(millis),
        "pause",
        || false,
    );
}

fn raw_stream(socket: &Path) -> UnixStream {
    let stream = UnixStream::connect(socket).expect("connect raw socket");
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .expect("read timeout");
    stream
        .set_write_timeout(Some(Duration::from_secs(10)))
        .expect("write timeout");
    stream
}

fn read_reply(stream: &mut UnixStream) -> io::Result<Value> {
    loop {
        let Some(frame) = read_frame(stream)? else {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "daemon closed connection without replying",
            ));
        };
        if frame.get("keepalive").is_some() && frame.get("ok").is_none() {
            continue;
        }
        return Ok(frame);
    }
}

fn raw_call(stream: &mut UnixStream, frame: &Value) -> Value {
    write_frame(stream, frame).expect("write request frame");
    read_reply(stream).expect("read reply frame")
}

fn write_raw_body(stream: &mut UnixStream, body: &[u8]) {
    stream
        .write_all(&(body.len() as u32).to_be_bytes())
        .expect("write length prefix");
    stream.write_all(body).expect("write frame body");
    stream.flush().expect("flush frame");
}

fn assert_parse_error(socket: &Path, body: &[u8], prop: &str) {
    let mut stream = raw_stream(socket);
    write_raw_body(&mut stream, body);
    let reply = read_reply(&mut stream).unwrap_or_else(|e| panic!("{prop}: no parse error reply: {e}"));
    assert_eq!(reply["ok"], json!(false), "{prop}: {reply}");
    assert_eq!(reply["error"]["code"], json!("PARSE_ERROR"), "{prop}: {reply}");
    assert!(
        !reply.as_object().is_some_and(|o| o.contains_key("id")),
        "{prop}: a parse error has no request id to echo: {reply}"
    );
    check_error("parse", &json!({}), &reply["error"]).unwrap_or_else(|e| panic!("{prop}: M-ALL-2: {e}"));
    assert!(
        read_frame(&mut stream).expect("read after parse error").is_none(),
        "{prop}: connection must close after a parse error"
    );
}

fn run_daemon_cli(sb: &Sandbox, args: &[&str]) -> ba_tear_bb::CmdOut {
    let mut cmd = sb.daemon_cmd();
    cmd.args(args);
    run_command(cmd, None, Duration::from_secs(15)).expect("run ba-daemon")
}

/// Directly spawned `ba-daemon` with captured stdout/stderr for READY/boot assertions.
struct RawDaemon {
    child: Option<Child>,
    socket: PathBuf,
    stdout_path: PathBuf,
    stderr_path: PathBuf,
}

impl RawDaemon {
    fn spawn(
        sb: &Sandbox,
        tag: &str,
        extra: &[&str],
        env: &[(&str, &str)],
    ) -> Result<Self, String> {
        let socket = sb.runtime_dir.join("sockets").join(format!("{tag}.sock"));
        let stdout_path = sb.path(format!("raw-{tag}.out"));
        let stderr_path = sb.path(format!("raw-{tag}.err"));
        let out = File::create(&stdout_path).map_err(|e| format!("create stdout: {e}"))?;
        let err = File::create(&stderr_path).map_err(|e| format!("create stderr: {e}"))?;
        let mut cmd = sb.daemon_cmd();
        cmd.arg("--socket")
            .arg(&socket)
            .arg("--session")
            .arg(tag)
            .args(extra);
        for (k, v) in env {
            cmd.env(k, v);
        }
        cmd.stdin(Stdio::null())
            .stdout(Stdio::from(out))
            .stderr(Stdio::from(err));
        let child = cmd.spawn().map_err(|e| format!("spawn ba-daemon: {e}"))?;
        Ok(Self {
            child: Some(child),
            socket,
            stdout_path,
            stderr_path,
        })
    }

    fn socket(&self) -> &Path {
        &self.socket
    }

    fn stdout(&self) -> String {
        fs::read_to_string(&self.stdout_path).unwrap_or_default()
    }

    fn stderr(&self) -> String {
        fs::read_to_string(&self.stderr_path).unwrap_or_default()
    }

    fn wait_ready(&mut self, timeout: Duration) -> Result<(), String> {
        let mut exited: Option<ExitStatus> = None;
        let stdout_path = self.stdout_path.clone();
        let result = wait_until(timeout, Duration::from_millis(20), "daemon READY line", || {
            if exited.is_none()
                && let Some(ref mut ch) = self.child
                && let Ok(Some(st)) = ch.try_wait()
            {
                exited = Some(st);
            }
            if exited.is_some() {
                return true;
            }
            fs::read_to_string(&stdout_path)
                .is_ok_and(|s| s.lines().any(|l| l.starts_with("READY ")))
        });
        if let Some(st) = exited {
            return Err(format!(
                "daemon exited before READY: {st:?}; stdout={:?} stderr={:?}",
                self.stdout(),
                self.stderr()
            ));
        }
        result.map_err(|e| format!("{e}; stdout={:?} stderr={:?}", self.stdout(), self.stderr()))
    }

    fn wait_exit(&mut self, timeout: Duration) -> Option<ExitStatus> {
        let status = wait_until_some(timeout, Duration::from_millis(20), "daemon exit", || {
            self.child.as_mut().and_then(|ch| ch.try_wait().ok().flatten())
        })
        .ok();
        if status.is_some() {
            self.child = None;
        }
        status
    }

    fn kill(&mut self) {
        if let Some(mut ch) = self.child.take() {
            let _ = ch.kill();
            let _ = ch.wait();
        }
    }
}

impl Drop for RawDaemon {
    fn drop(&mut self) {
        self.kill();
    }
}

struct TempRoot(PathBuf);

impl Drop for TempRoot {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn valid_session_id(id: &str) -> bool {
    let bytes = id.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= 64
        && bytes[0].is_ascii_alphanumeric()
        && bytes
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || matches!(*b, b'.' | b'_' | b'-'))
}

fn wait_job_state(c: &mut Client, job_id: &str, want: &str, timeout: Duration) {
    wait_until_some(
        timeout,
        Duration::from_millis(15),
        &format!("job {job_id} reaching {want}"),
        || {
            let view = c.ok("job.status", json!({"job_id": job_id})).ok()?;
            (view["state"].as_str() == Some(want)).then_some(())
        },
    )
    .unwrap_or_else(|e| panic!("P-BB-02-9: {e}"));
}

// ---------------------------------------------------------------------------
// P-BB-02-1: v6 framing, malformed bodies, parser limits
// ---------------------------------------------------------------------------

/// P-BB-02-1: fragmented valid frames, zero-length frames, >32 MiB declared prefix,
/// truncated payloads, invalid UTF-8, malformed JSON, non-object arrays, empty/unknown
/// commands. Parse errors answer PARSE_ERROR without an id and close only that connection;
/// the daemon keeps serving fresh and existing connections.
#[test]
fn p_bb_02_1_raw_v6_framing_fragments_limits_and_parse_errors() {
    let sb = Sandbox::new("t02-frame").expect("sandbox");
    let mut d = Daemon::start_in(&sb, DaemonOpts::direct("frame").idle_shutdown(0)).expect("daemon");
    let socket = d.socket().to_path_buf();

    // Fragmented valid request: one byte per prefix byte, then small payload chunks.
    {
        let mut stream = raw_stream(&socket);
        let body = serde_json::to_vec(&json!({
            "id": "frag",
            "cmd": "session.ping",
            "params": {},
            "protocol": PROTOCOL_VERSION,
        }))
        .expect("encode request");
        for byte in (body.len() as u32).to_be_bytes() {
            stream.write_all(&[byte]).expect("write prefix byte");
            stream.flush().expect("flush");
        }
        for chunk in body.chunks(3) {
            stream.write_all(chunk).expect("write payload chunk");
            stream.flush().expect("flush");
        }
        let reply = read_reply(&mut stream).expect("fragmented reply");
        assert_eq!(reply["ok"], json!(true), "P-BB-02-1 fragmented: {reply}");
        assert_eq!(reply["id"], json!("frag"));
        assert_eq!(reply["result"]["pong"], json!(true));
    }

    // Zero-length frame.
    assert_parse_error(&socket, b"", "P-BB-02-1 zero-length");

    // Declared length above the 32 MiB cap is rejected from the 4-byte prefix alone.
    {
        let mut stream = raw_stream(&socket);
        stream
            .write_all(&((MAX_FRAME_BYTES + 1) as u32).to_be_bytes())
            .expect("write oversized prefix");
        stream.flush().expect("flush");
        let reply = read_reply(&mut stream).expect("oversize parse error");
        assert_eq!(reply["error"]["code"], json!("PARSE_ERROR"), "P-BB-02-1 oversize: {reply}");
        assert!(!reply.as_object().is_some_and(|o| o.contains_key("id")));
        assert!(
            read_frame(&mut stream).expect("after oversize").is_none(),
            "P-BB-02-1 oversize: connection must close"
        );
    }

    // Truncated payload: declared 64 bytes, send 5 and shut down writes.
    {
        let mut stream = raw_stream(&socket);
        stream.write_all(&64u32.to_be_bytes()).expect("write prefix");
        stream.write_all(b"{\"cmd\"").expect("write partial payload");
        stream.flush().expect("flush");
        stream
            .shutdown(std::net::Shutdown::Write)
            .expect("shutdown write");
        let reply = read_reply(&mut stream).expect("truncated parse error");
        assert_eq!(reply["error"]["code"], json!("PARSE_ERROR"), "P-BB-02-1 trunc: {reply}");
        assert!(read_frame(&mut stream).expect("after truncated").is_none());
    }

    // Invalid UTF-8 payload.
    assert_parse_error(&socket, &[0xff, 0xfe], "P-BB-02-1 utf8");
    // Malformed JSON and non-object array.
    assert_parse_error(&socket, b"{x}", "P-BB-02-1 malformed-json");
    assert_parse_error(&socket, b"[null,\"\"]", "P-BB-02-1 array-not-object");

    // Empty cmd is UNKNOWN_COMMAND and keeps the connection usable.
    {
        let mut stream = raw_stream(&socket);
        let reply = raw_call(
            &mut stream,
            &json!({"id": "empty", "cmd": "", "params": {}, "protocol": PROTOCOL_VERSION}),
        );
        assert_eq!(reply["ok"], json!(false), "P-BB-02-1 empty cmd: {reply}");
        assert_eq!(reply["error"]["code"], json!("UNKNOWN_COMMAND"), "{reply}");
        assert_eq!(reply["id"], json!("empty"));
        check_error("", &json!({}), &reply["error"]).expect("M-ALL-2 empty cmd");

        let after = raw_call(
            &mut stream,
            &json!({"id": "after-empty", "cmd": "session.ping", "params": {}, "protocol": PROTOCOL_VERSION}),
        );
        assert_eq!(after["ok"], json!(true), "{after}");
        assert_eq!(after["id"], json!("after-empty"));

        let unknown = raw_call(
            &mut stream,
            &json!({"id": "unk", "cmd": "scene.no_such_command", "params": {}, "protocol": PROTOCOL_VERSION}),
        );
        assert_eq!(unknown["error"]["code"], json!("UNKNOWN_COMMAND"), "{unknown}");
        assert_eq!(unknown["id"], json!("unk"));
        check_error("scene.no_such_command", &json!({}), &unknown["error"])
            .expect("M-ALL-2 unknown cmd");
    }

    d.ping().expect("P-BB-02-1 daemon still answers");
    d.finish().expect("P-BB-02-1 M-ALL-3");
}

/// P-BB-02-1 (PBT): any malformed frame shape is answered with PARSE_ERROR and no id,
/// then the daemon continues serving a fresh client.
#[test]
fn p_bb_02_1_malformed_frames_parse_error_pbt() {
    let sb = Sandbox::new("t02-parse-pbt").expect("sandbox");
    let mut d = Daemon::start_in(&sb, DaemonOpts::direct("parse-pbt").idle_shutdown(0))
        .expect("daemon");
    let socket = d.socket().to_path_buf();
    bb_property(
        "P-BB-02-1",
        20,
        gens::tuple((
            gens::u8_range(0..=5),
            gens::alphanumeric().min_len(0).max_len(8),
        )),
        |_cx, (kind, text)| {
            let body: Vec<u8> = match kind {
                0 => b"[null,\"\"]".to_vec(),
                1 => b"{\"cmd\":\"session.ping\"".to_vec(),
                2 => format!("{{\"cmd\":{text}}}").into_bytes(),
                3 => serde_json::to_vec(&json!([text])).expect("encode array"),
                4 => serde_json::to_vec(&json!({"params": {}})).expect("encode object"),
                _ => text.clone().into_bytes(),
            };
            let mut stream = match UnixStream::connect(&socket) {
                Ok(s) => s,
                Err(e) => {
                    prop_assert!(false, "P-BB-02-1 connect: {e}");
                    return;
                }
            };
            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
            let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
            write_raw_body(&mut stream, &body);
            let reply = match read_reply(&mut stream) {
                Ok(v) => v,
                Err(e) => {
                    prop_assert!(false, "P-BB-02-1 kind={kind} text={text:?}: no reply: {e}");
                    return;
                }
            };
            prop_assert_eq!(reply["ok"].as_bool(), Some(false), "P-BB-02-1 reply {reply}");
            prop_assert_eq!(
                reply["error"]["code"].as_str(),
                Some("PARSE_ERROR"),
                "P-BB-02-1 kind={kind} text={text:?}: {reply}"
            );
            prop_assert!(
                !reply.as_object().is_some_and(|o| o.contains_key("id")),
                "P-BB-02-1 parse error echoed an id: {reply}"
            );
            prop_assert!(
                check_error("parse", &json!({}), &reply["error"]).is_ok(),
                "P-BB-02-1 M-ALL-2 violated: {reply}"
            );
            match read_frame(&mut stream) {
                Ok(None) => {}
                other => prop_assert!(false, "P-BB-02-1 connection not closed: {other:?}"),
            }
            let mut ping = match Client::connect(&socket, None) {
                Ok(c) => c,
                Err(e) => {
                    prop_assert!(false, "P-BB-02-1 fresh connect: {e}");
                    return;
                }
            };
            prop_assert!(
                ping.ok("session.ping", json!({})).is_ok_and(|v| v["pong"] == json!(true)),
                "P-BB-02-1 daemon stopped serving after malformed frame"
            );
        },
    )
    .check();
    d.finish().expect("P-BB-02-1 PBT M-ALL-3");
}

// ---------------------------------------------------------------------------
// P-BB-02-2: protocol gating, token auth, response envelope
// ---------------------------------------------------------------------------

/// P-BB-02-2 (PBT): protocol version, token and command combinations follow the exact
/// gating order (protocol mismatch before auth; ping bypasses protocol gate), and every
/// response carries ok/ms/id/build with M-ALL-2 error bodies.
#[test]
fn p_bb_02_2_protocol_gating_auth_and_envelope_pbt() {
    let sb = Sandbox::new("t02-proto-pbt").expect("sandbox");
    let mut d = Daemon::start_in(
        &sb,
        DaemonOpts::direct("proto-pbt")
            .token("s3cr3t-token")
            .idle_shutdown(0),
    )
    .expect("daemon");
    let socket = d.socket().to_path_buf();
    let daemon_pid = lock_holder_pid(d.life_lock());
    bb_property(
        "P-BB-02-2",
        20,
        gens::tuple((
            gens::u8_range(0..=8),
            gens::u8_range(0..=3),
            gens::u8_range(0..=2),
        )),
        |_cx, (protocol_idx, token_idx, cmd_idx)| {
            let protocol = u32::from(protocol_idx);
            let token = match token_idx {
                0 => None,
                1 => Some("wrong-token".to_string()),
                2 => Some(String::new()),
                _ => Some("s3cr3t-token".to_string()),
            };
            let cmd = ["session.ping", "config.get", "scene.no_such_command"][usize::from(cmd_idx)];
            let mut client = match Client::connect(&socket, token.clone()) {
                Ok(c) => c,
                Err(e) => {
                    prop_assert!(false, "P-BB-02-2 connect: {e}");
                    return;
                }
            };
            client.set_timeout(Duration::from_secs(5));
            let reply = match client.call_with_protocol(cmd, json!({}), protocol) {
                Ok(r) => r,
                Err(e) => {
                    prop_assert!(false, "P-BB-02-2 protocol={protocol} token={token_idx} cmd={cmd}: {e}");
                    return;
                }
            };
            let raw = reply.raw.clone();
            let ms = raw["ms"].as_f64().unwrap_or(f64::NAN);
            prop_assert!(ms.is_finite() && ms >= 0.0, "P-BB-02-2 bad ms in {raw}");
            prop_assert!(
                ((ms * 1000.0) - (ms * 1000.0).round()).abs() < 1e-6,
                "P-BB-02-2 ms not rounded to 3 decimals: {ms} in {raw}"
            );
            prop_assert!(
                raw["build"].as_str().is_some_and(|b| !b.is_empty()),
                "P-BB-02-2 missing build: {raw}"
            );
            prop_assert_eq!(raw["id"].as_str(), Some(reply.id.as_str()), "P-BB-02-2 id echo");
            let expected_err = if protocol != PROTOCOL_VERSION && cmd != "session.ping" {
                Some(ErrorCode::InvalidState)
            } else if token.as_deref() != Some("s3cr3t-token") {
                Some(ErrorCode::AuthError)
            } else if cmd == "scene.no_such_command" {
                Some(ErrorCode::UnknownCommand)
            } else {
                None
            };
            match expected_err {
                None => {
                    prop_assert_eq!(raw["ok"].as_bool(), Some(true), "P-BB-02-2 {cmd} {raw}");
                    prop_assert!(reply.error.is_none(), "P-BB-02-2 unexpected error {raw}");
                    let result = &raw["result"];
                    prop_assert!(result.is_object(), "P-BB-02-2 result not object: {raw}");
                    if cmd == "session.ping" {
                        prop_assert_eq!(result["pong"].as_bool(), Some(true), "P-BB-02-2 {raw}");
                        prop_assert_eq!(result["protocol"].as_u64(), Some(6), "P-BB-02-2 {raw}");
                        prop_assert_eq!(
                            result["session_id"].as_str(),
                            Some("proto-pbt"),
                            "P-BB-02-2 {raw}"
                        );
                        prop_assert_eq!(
                            result["pid"].as_u64(),
                            daemon_pid.map(u64::from),
                            "P-BB-02-2 ping pid {raw}"
                        );
                    } else {
                        prop_assert!(result["config"].is_object(), "P-BB-02-2 {raw}");
                    }
                }
                Some(code) => {
                    prop_assert_eq!(raw["ok"].as_bool(), Some(false), "P-BB-02-2 {raw}");
                    let Some(err) = reply.error.as_ref() else {
                        prop_assert!(false, "P-BB-02-2 missing error body: {raw}");
                        return;
                    };
                    prop_assert_eq!(err.code, code, "P-BB-02-2 protocol={protocol} token={token_idx} cmd={cmd}");
                    prop_assert!(!err.message.trim().is_empty(), "P-BB-02-2 empty message");
                    prop_assert!(
                        err.fix_hint.as_deref().is_some_and(|h| !h.trim().is_empty()),
                        "P-BB-02-2 empty fix_hint for {code}"
                    );
                    if code == ErrorCode::InvalidState {
                        prop_assert!(
                            err.message.starts_with("ba protocol mismatch:"),
                            "P-BB-02-2 mismatch message: {}", err.message
                        );
                        let details = err.details.as_ref().expect("protocol details");
                        prop_assert_eq!(details["daemon_protocol"].as_u64(), Some(6));
                        prop_assert_eq!(
                            details["client_protocol"].as_u64(),
                            Some(u64::from(protocol))
                        );
                        prop_assert!(
                            details["daemon_build"].as_str().is_some_and(|b| !b.is_empty()),
                            "P-BB-02-2 details: {details}"
                        );
                    }
                }
            }
        },
    )
    .check();
    d.finish().expect("P-BB-02-2 PBT M-ALL-3");
}

// ---------------------------------------------------------------------------
// P-BB-02-3: token auth modes and supervisor token hygiene
// ---------------------------------------------------------------------------

/// P-BB-02-3: --token requires the exact token and auth failures do not execute a
/// command; explicit --token "" requires a present empty token; empty BAKU_TOKEN disables
/// auth while non-empty BAKU_TOKEN requires it; supervised daemons never put the token in
/// argv.
#[test]
fn p_bb_02_3_token_auth_modes_and_supervisor_token_hygiene() {
    // 1. Explicit non-empty --token.
    {
        let sb = Sandbox::new("t02-tok-secret").expect("sandbox");
        let mut d = Daemon::start_in(
            &sb,
            DaemonOpts::direct("tok-secret")
                .token("secret-token")
                .idle_shutdown(0),
        )
        .expect("daemon");
        let mut bad = Client::connect(d.socket(), Some("wrong".to_string())).expect("connect");
        bad.err(
            "P-BB-02-3",
            "session.reset",
            json!({"width": 64, "height": 32, "samples": 2}),
            ErrorCode::AuthError,
        )
        .expect("wrong token must be AUTH_ERROR and not run");
        let mut missing = Client::connect(d.socket(), None).expect("connect");
        missing
            .err("P-BB-02-3", "session.ping", json!({}), ErrorCode::AuthError)
            .expect("missing token must be AUTH_ERROR");

        let mut ok = d.client().expect("valid client");
        let inspect = ok.ok("scene.inspect", json!({})).expect("scene.inspect");
        assert_eq!(
            inspect["resolution"],
            json!([1920, 1080, 100]),
            "P-BB-02-3: an AUTH_ERROR request must not have executed session.reset"
        );
        let reset = ok
            .ok(
                "session.reset",
                json!({"width": 64, "height": 32, "samples": 2}),
            )
            .expect("reset with valid token");
        assert_eq!(reset["object_count"], json!(0), "P-BB-02-3: {reset}");
        let inspect = ok.ok("scene.inspect", json!({})).expect("scene.inspect");
        assert_eq!(
            inspect["resolution"],
            json!([64, 32, 100]),
            "P-BB-02-3: valid session.reset must apply"
        );
        d.finish().expect("P-BB-02-3 M-ALL-3");
    }

    // 2. Explicit --token "" requires a present empty token.
    {
        let sb = Sandbox::new("t02-tok-empty").expect("sandbox");
        let mut raw = RawDaemon::spawn(
            &sb,
            "tok-empty",
            &["--no-gpu", "--no-idle", "--token", ""],
            &[],
        )
        .expect("spawn empty-token daemon");
        raw.wait_ready(Duration::from_secs(30))
            .unwrap_or_else(|e| panic!("P-BB-02-3 empty token READY: {e}"));
        let mut missing = Client::connect(raw.socket(), None).expect("connect");
        missing
            .err("P-BB-02-3", "session.ping", json!({}), ErrorCode::AuthError)
            .expect("missing token on --token '' daemon");
        let mut wrong = Client::connect(raw.socket(), Some("x".to_string())).expect("connect");
        wrong
            .err("P-BB-02-3", "session.ping", json!({}), ErrorCode::AuthError)
            .expect("wrong token on --token '' daemon");
        let mut empty = Client::connect(raw.socket(), Some(String::new())).expect("connect");
        let ping = empty.ok("session.ping", json!({})).expect("empty token ping");
        assert_eq!(ping["pong"], json!(true), "P-BB-02-3: {ping}");
        assert_eq!(ping["session_id"], json!("tok-empty"));
        let bye = empty
            .ok("session.shutdown", json!({}))
            .expect("shutdown empty-token daemon");
        assert_eq!(bye["bye"], json!(true));
        drop(empty);
        assert_eq!(
            raw.wait_exit(Duration::from_secs(10)).and_then(|st| st.code()),
            Some(0),
            "P-BB-02-3 empty-token daemon exit"
        );
    }

    // 3. Empty BAKU_TOKEN env disables auth.
    {
        let sb = Sandbox::new("t02-tok-env-empty").expect("sandbox");
        let mut raw = RawDaemon::spawn(
            &sb,
            "tok-env-empty",
            &["--no-gpu", "--no-idle"],
            &[("BAKU_TOKEN", "")],
        )
        .expect("spawn env-empty daemon");
        raw.wait_ready(Duration::from_secs(30))
            .unwrap_or_else(|e| panic!("P-BB-02-3 env-empty READY: {e}"));
        let mut c = Client::connect(raw.socket(), None).expect("connect");
        let ping = c
            .ok("session.ping", json!({}))
            .expect("empty BAKU_TOKEN must leave auth disabled");
        assert_eq!(ping["session_id"], json!("tok-env-empty"));
        c.ok("session.shutdown", json!({})).expect("shutdown");
        drop(c);
        assert_eq!(
            raw.wait_exit(Duration::from_secs(10)).and_then(|st| st.code()),
            Some(0)
        );
    }

    // 4. Non-empty BAKU_TOKEN env requires the exact token.
    {
        let sb = Sandbox::new("t02-tok-env").expect("sandbox");
        let mut raw = RawDaemon::spawn(
            &sb,
            "tok-env",
            &["--no-gpu", "--no-idle"],
            &[("BAKU_TOKEN", "env-secret")],
        )
        .expect("spawn env-token daemon");
        raw.wait_ready(Duration::from_secs(30))
            .unwrap_or_else(|e| panic!("P-BB-02-3 env-token READY: {e}"));
        let mut missing = Client::connect(raw.socket(), None).expect("connect");
        missing
            .err("P-BB-02-3", "session.ping", json!({}), ErrorCode::AuthError)
            .expect("missing token on BAKU_TOKEN daemon");
        let mut good = Client::connect(raw.socket(), Some("env-secret".to_string())).expect("connect");
        let ping = good.ok("session.ping", json!({})).expect("env token ping");
        assert_eq!(ping["session_id"], json!("tok-env"));
        good.ok("session.shutdown", json!({})).expect("shutdown");
        drop(good);
        assert_eq!(
            raw.wait_exit(Duration::from_secs(10)).and_then(|st| st.code()),
            Some(0)
        );
    }

    // 5. A supervised daemon's token is in the record/environment, never argv.
    {
        let sb = Sandbox::new("t02-tok-sup").expect("sandbox");
        let mut d = Daemon::start_in(&sb, DaemonOpts::supervised("tok-sup").idle_shutdown(0))
            .expect("supervised daemon");
        let rec = sb
            .session_record("tok-sup")
            .expect("supervisor writes a session record");
        assert!(!rec.token.is_empty(), "P-BB-02-3: record token must be non-empty");
        let cmdline = fs::read_to_string(format!("/proc/{}/cmdline", d.pid())).unwrap_or_default();
        let args: Vec<&str> = cmdline.split('\0').filter(|s| !s.is_empty()).collect();
        assert!(
            !args.iter().any(|a| *a == rec.token),
            "P-BB-02-3: daemon token leaked into argv: {args:?}"
        );
        let mut missing = Client::connect(d.socket(), None).expect("connect");
        missing
            .err("P-BB-02-3", "session.ping", json!({}), ErrorCode::AuthError)
            .expect("supervised session requires its record token");
        let mut good = Client::connect(d.socket(), d.token().map(str::to_owned)).expect("connect");
        let ping = good.ok("session.ping", json!({})).expect("ping with record token");
        assert_eq!(ping["session_id"], json!("tok-sup"));
        drop(good);
        d.finish().expect("P-BB-02-3 supervised M-ALL-3");
    }
}

// ---------------------------------------------------------------------------
// P-BB-02-4: boot stages, READY, CLI flags, exit codes, retention cap
// ---------------------------------------------------------------------------

/// P-BB-02-4: --help exits 0; unknown args/invalid idle/max-jobs/conflicting GPU flags exit
/// 2; an overlong socket path exits 1 with the runtime hint; a direct daemon prints boot
/// stages in order and READY before answering ping; --max-jobs 1 still retains 8 finished
/// jobs; session.shutdown closes the connection and exits 0 with a clean diag.
#[test]
fn p_bb_02_4_boot_stage_ready_cli_flags_and_exit_codes() {
    let sb = Sandbox::new("t02-boot").expect("sandbox");

    let help = run_daemon_cli(&sb, &["--help"]);
    help.assert_exit("P-BB-02-4 help", 0);
    assert!(
        help.stdout.contains("Usage: ba daemon serve"),
        "P-BB-02-4 help output: {}",
        help.summary()
    );
    assert!(
        help.stdout.contains("--socket"),
        "P-BB-02-4 help must document flags: {}",
        help.summary()
    );

    for bad in [
        &["--bogus"][..],
        &["--idle-shutdown", "abc"][..],
        &["--max-jobs", "xyz"][..],
        &["--in-process-gpu", "--no-gpu"][..],
    ] {
        let out = run_daemon_cli(&sb, bad);
        out.assert_exit("P-BB-02-4 invalid flag", 2);
        assert!(
            !out.stderr.trim().is_empty(),
            "P-BB-02-4 invalid flags must explain on stderr: {bad:?}"
        );
    }

    let long_socket = format!("/tmp/{}/s.sock", "p".repeat(120));
    let overlong = run_daemon_cli(
        &sb,
        &["--socket", long_socket.as_str(), "--no-gpu", "--no-idle"],
    );
    overlong.assert_exit("P-BB-02-4 overlong socket", 1);
    assert!(
        overlong.stderr.contains("BAKU_RUNTIME_DIR"),
        "P-BB-02-4 overlong socket hint: {}",
        overlong.summary()
    );

    // Direct daemon: separate stdout/stderr to check READY and boot stage ordering.
    let mut raw = RawDaemon::spawn(
        &sb,
        "boot",
        &[
            "--no-gpu",
            "--no-idle",
            "--log-level",
            "debug",
            "--max-jobs",
            "1",
        ],
        &[],
    )
    .unwrap_or_else(|e| panic!("P-BB-02-4 spawn: {e}"));
    raw.wait_ready(Duration::from_secs(30))
        .unwrap_or_else(|e| panic!("P-BB-02-4 READY: {e}"));
    assert!(
        fs::symlink_metadata(raw.socket()).is_ok(),
        "P-BB-02-4: the socket exists when READY is printed"
    );
    let sockets_dir = raw.socket().parent().expect("socket parent");
    assert_eq!(
        mode(sockets_dir),
        0o700,
        "P-BB-02-4: daemon-created sockets dir must be private"
    );
    assert_eq!(
        mode(raw.socket()),
        0o600,
        "P-BB-02-4: socket file must be 0600"
    );

    let ready_line = format!("READY {}", raw.socket().display());
    let stdout = raw.stdout();
    let ready_lines: Vec<&str> = stdout
        .lines()
        .filter(|l| l.starts_with("READY "))
        .collect();
    assert_eq!(
        ready_lines,
        vec![ready_line.as_str()],
        "P-BB-02-4: stdout must carry exactly one READY <socket> line"
    );

    let stderr_text = raw.stderr();
    let stages: Vec<&str> = stderr_text
        .lines()
        .filter_map(|l| l.strip_prefix("[ba-daemon] boot: "))
        .collect();
    let expected_stages = ["setup", "lock", "blender", "devices", "socket"];
    let mut cursor = 0usize;
    for stage in &stages {
        assert!(
            matches!(
                *stage,
                "setup" | "lock" | "residency" | "blender" | "devices" | "socket"
            ),
            "P-BB-02-4 unknown boot stage {stage:?} in {stages:?}"
        );
        if let Some(pos) = expected_stages[cursor..].iter().position(|e| e == stage) {
            cursor += pos + 1;
        }
    }
    assert_eq!(
        cursor,
        expected_stages.len(),
        "P-BB-02-4 boot stages missing or out of order: {stages:?}"
    );
    assert_eq!(stages.first().copied(), Some("setup"));
    assert_eq!(stages.last().copied(), Some("socket"));

    let lock = life_lock_path(&sb.runtime_dir, "boot");
    let mut c = Client::connect(raw.socket(), None).expect("connect boot daemon");
    let ping = c.ok("session.ping", json!({})).expect("boot ping");
    assert_eq!(ping["pong"], json!(true), "P-BB-02-4: {ping}");
    assert_eq!(ping["session_id"], json!("boot"));
    assert_eq!(ping["protocol"], json!(6));
    assert_eq!(ping["stopping"], json!(false));
    assert_eq!(ping["parking"], json!(false));
    assert_eq!(ping["running"], Value::Null);
    assert_eq!(ping["gpu"]["enabled"], json!(false));
    assert_eq!(ping["gpu"]["backend"], json!("NONE"));
    assert_eq!(ping["gpu"]["cycles_device"], json!("CPU"));
    assert_eq!(ping["clean_park"]["format"], json!(1));
    assert_eq!(
        ping["pid"].as_u64(),
        lock_holder_pid(&lock).map(u64::from),
        "P-BB-02-4: ping pid matches life-lock holder"
    );

    // --max-jobs 1 is clamped to at least 8 retained finished jobs.
    for _ in 0..10 {
        let accepted = c
            .ok(
                "daemon.selftest",
                json!({"steps": 1, "step_ms": 0, "background": true}),
            )
            .expect("submit selftest");
        assert_eq!(accepted["accepted"], json!(true), "P-BB-02-4: {accepted}");
        let job_id = accepted["job_id"].as_str().expect("job_id").to_string();
        let done = c
            .ok(
                "job.wait",
                json!({"job_id": job_id, "timeout_ms": 5000}),
            )
            .expect("job.wait selftest");
        assert_eq!(done["state"], json!("succeeded"), "P-BB-02-4: {done}");
        assert_eq!(done["result"]["steps"], json!(1), "P-BB-02-4: {done}");
    }
    let list = c.ok("job.list", json!({"limit": 1000})).expect("job.list");
    assert_eq!(
        list["count"], json!(8),
        "P-BB-02-4: --max-jobs 1 retains at least 8 finished jobs: {list}"
    );
    assert_eq!(list["total"], json!(8), "P-BB-02-4: {list}");
    drop(c);

    let mut stream = raw_stream(raw.socket());
    let bye = raw_call(
        &mut stream,
        &json!({"id": "shut", "cmd": "session.shutdown", "params": {}, "protocol": PROTOCOL_VERSION}),
    );
    assert_eq!(bye["ok"], json!(true), "P-BB-02-4 shutdown: {bye}");
    assert_eq!(bye["result"]["bye"], json!(true));
    assert_eq!(bye["result"]["session_id"], json!("boot"));
    assert_eq!(bye["result"]["pid"], ping["pid"]);
    assert!(
        read_frame(&mut stream).expect("read after shutdown").is_none(),
        "P-BB-02-4: connection closes immediately after session.shutdown"
    );
    drop(stream);

    let status = raw
        .wait_exit(Duration::from_secs(10))
        .expect("P-BB-02-4: daemon must exit after session.shutdown");
    assert_eq!(
        status.code(),
        Some(0),
        "P-BB-02-4: clean shutdown exit status {status:?}"
    );
    wait_path_gone(raw.socket(), Duration::from_secs(3)).expect("P-BB-02-4 socket removed");
    wait_path_gone(&lock, Duration::from_secs(3)).expect("P-BB-02-4 lock removed");
    let diag_path = sb.runtime_dir.join("logs").join("boot.diag.json");
    let diag: Value =
        serde_json::from_slice(&fs::read(&diag_path).expect("read diag.json")).expect("diag JSON");
    assert_eq!(
        diag["clean_exit"],
        json!(true),
        "P-BB-02-4 clean exit diag: {diag}"
    );
}

// ---------------------------------------------------------------------------
// P-BB-02-5: runtime layout, session id grammar, long hashed sockets
// ---------------------------------------------------------------------------

/// P-BB-02-5 (PBT): session id validation in the CLI matches the 1..=64 byte grammar
/// starting with ASCII alphanumeric, [A-Za-z0-9._-] only. Invalid ids fail with exit 2 and
/// PARSE_ERROR without starting anything.
#[test]
fn p_bb_02_5_session_id_grammar_pbt() {
    let sb = Sandbox::new("t02-id-pbt").expect("sandbox");
    bb_property(
        "P-BB-02-5",
        16,
        gens::tuple((
            gens::alphanumeric().min_len(0).max_len(64),
            gens::u8_range(0..=4),
        )),
        |_cx, (base, how)| {
            let id = match how {
                0 => base.clone(),
                1 => format!(".{base}"),
                2 => format!("{base}/x"),
                3 => format!("-{base}"),
                _ => "x".repeat(65),
            };
            let valid = valid_session_id(&id);
            let out = match sb.ba_session(&id, &["--no-start", "session.ping"]) {
                Ok(o) => o,
                Err(e) => {
                    prop_assert!(false, "P-BB-02-5 run ba for id {id:?}: {e:#}");
                    return;
                }
            };
            prop_assert!(
                !out.stderr.contains("panicked at ") && out.signal().is_none(),
                "P-BB-02-5 id {id:?} crashed: {}",
                out.summary()
            );
            if valid {
                prop_assert!(
                    out.err_code().as_deref() != Some("PARSE_ERROR"),
                    "P-BB-02-5 valid id {id:?} rejected: {}",
                    out.summary()
                );
                let lock = life_lock_path(&sb.runtime_dir, &id);
                prop_assert!(
                    !is_flock_held(&lock),
                    "P-BB-02-5 --no-start spawned a daemon for {id:?}"
                );
            } else {
                prop_assert_eq!(out.code, Some(2), "P-BB-02-5 invalid id {id:?}: {}", out.summary());
                prop_assert_eq!(
                    out.err_code().as_deref(),
                    Some("PARSE_ERROR"),
                    "P-BB-02-5 invalid id {id:?}: {}",
                    out.summary()
                );
            }
        },
    )
    .check();
}

/// P-BB-02-5: default socket path follows <rt>/sockets/<id>.sock with 0600 mode; a 64-byte
/// session id whose plain path exceeds 100 bytes uses the deterministic FNV-1a socket hash
/// <rt>/s/<16hex>.sock; invalid ids rejected by the supervisor create no files; stopping
/// the long-id session cleans its socket, record and lock.
#[test]
fn p_bb_02_5_runtime_layout_long_ids_and_invalid_ids() {
    let sb = Sandbox::new("t02-layout").expect("sandbox");
    let expected = socket_path_for(&sb.runtime_dir, "layout");
    {
        let mut d = Daemon::start_in(&sb, DaemonOpts::direct("layout").idle_shutdown(0))
            .expect("short daemon");
        assert_eq!(d.socket(), expected.as_path(), "P-BB-02-5 default socket path");
        assert!(
            fs::symlink_metadata(&expected).is_ok(),
            "P-BB-02-5: {expected:?} exists while running"
        );
        assert_eq!(mode(&expected), 0o600, "P-BB-02-5 socket mode");
        d.finish().expect("P-BB-02-5 short M-ALL-3");
        wait_path_gone(&expected, Duration::from_secs(3)).expect("short socket removed");
    }

    // 64-byte valid session id with a runtime root long enough to force hashing (>100).
    let id = format!("L{}", "a".repeat(63));
    assert_eq!(id.len(), 64, "P-BB-02-5 long id");
    let root_name = format!("t02-rt-{}", sb.id);
    let long_root = PathBuf::from("/tmp").join(&root_name);
    let candidate = long_root.join("sockets").join(format!("{id}.sock"));
    assert!(
        candidate.as_os_str().as_encoded_bytes().len() > MAX_SOCKET_PATH_BYTES,
        "P-BB-02-5 test root must force hashing: {}",
        candidate.display()
    );
    assert!(
        long_root.as_os_str().as_encoded_bytes().len() <= 64,
        "P-BB-02-5 hashed root must fit the socket limit: {}",
        long_root.display()
    );
    fs::create_dir_all(&long_root).expect("create long runtime root");
    fs::set_permissions(&long_root, fs::Permissions::from_mode(0o700)).expect("chmod root");
    let _guard = TempRoot(long_root.clone());

    let root_str = long_root.to_string_lossy().into_owned();
    let start = sb
        .ba_env(
            &["--session", &id, "daemon", "start"],
            &[("BAKU_RUNTIME_DIR", Some(root_str.as_str()))],
        )
        .expect("start long-id daemon");
    start.assert_ok("P-BB-02-5 long-id start");
    let status = start.result().expect("start result");
    assert_eq!(status["session_id"], json!(id), "P-BB-02-5: {status}");
    assert_eq!(status["running"], json!(true), "P-BB-02-5: {status}");
    assert_eq!(status["socket_exists"], json!(true), "P-BB-02-5: {status}");

    let rec_path = session_record_path(&long_root, &id);
    let rec: SessionRecord = serde_json::from_slice(
        &fs::read(&rec_path).expect("read long-id session record"),
    )
    .expect("parse record");
    let expected_sock = socket_path_for(&long_root, &id);
    assert_eq!(rec.socket_path, expected_sock, "P-BB-02-5 hashed socket path");
    assert_eq!(
        rec.socket_path.parent(),
        Some(long_root.join("s").as_path()),
        "P-BB-02-5 hashed socket lives under <rt>/s"
    );
    assert!(
        rec.socket_path.as_os_str().as_encoded_bytes().len() <= MAX_SOCKET_PATH_BYTES,
        "P-BB-02-5 hashed socket path fits the 100-byte limit"
    );
    let mut key = Vec::new();
    key.extend_from_slice(long_root.as_os_str().as_encoded_bytes());
    key.push(0);
    key.extend_from_slice(id.as_bytes());
    assert_eq!(
        rec.socket_path.file_name().and_then(|n| n.to_str()),
        Some(format!("{:016x}.sock", fnv1a64(&key)).as_str()),
        "P-BB-02-5 FNV-1a hashed socket filename"
    );
    assert_eq!(
        status["socket_path"].as_str(),
        Some(rec.socket_path.to_string_lossy().as_ref())
    );

    let mut client =
        Client::connect(&rec.socket_path, Some(rec.token.clone())).expect("connect hashed socket");
    let pong = client.ok("session.ping", json!({})).expect("long-id ping");
    assert_eq!(pong["session_id"], json!(id), "P-BB-02-5: {pong}");
    assert_eq!(pong["pid"], status["pid"], "P-BB-02-5: {pong}");
    drop(client);

    let stop = sb
        .ba_env(
            &["--session", &id, "daemon", "stop"],
            &[("BAKU_RUNTIME_DIR", Some(root_str.as_str()))],
        )
        .expect("stop long-id daemon");
    stop.assert_ok("P-BB-02-5 long-id stop");
    assert_eq!(
        stop.result().expect("stop result")["stopped"],
        json!(true),
        "P-BB-02-5 stop result: {}",
        stop.summary()
    );
    assert!(
        wait_lock_gone(&life_lock_path(&long_root, &id), Duration::from_secs(5)),
        "P-BB-02-5 long-id life lock released"
    );
    wait_path_gone(&rec.socket_path, Duration::from_secs(5)).expect("hashed socket removed");
    wait_path_gone(&rec_path, Duration::from_secs(5)).expect("record removed");

    // Invalid ids never reach the filesystem.
    let sessions_dir = sb.runtime_dir.join("sessions");
    let before_entries = fs::read_dir(&sessions_dir).map_or(0, Iterator::count);
    for bad in [
        String::new(),
        ".hidden".to_string(),
        "-dash".to_string(),
        "_under".to_string(),
        "a b".to_string(),
        "a/b".to_string(),
        "a\nb".to_string(),
        "é".to_string(),
        "x".repeat(65),
    ] {
        let out = sb
            .ba_session(&bad, &["--no-start", "session.ping"])
            .expect("run ba invalid id");
        out.assert_exit("P-BB-02-5 invalid id", 2);
        assert_eq!(
            out.err_code().as_deref(),
            Some("PARSE_ERROR"),
            "P-BB-02-5 invalid id {bad:?}: {}",
            out.summary()
        );
    }
    let after_entries = fs::read_dir(&sessions_dir).map_or(0, Iterator::count);
    assert_eq!(
        before_entries, after_entries,
        "P-BB-02-5: invalid session ids must not create registry files"
    );
}

// ---------------------------------------------------------------------------
// P-BB-02-6: life lock, SIGKILL stale state, snapshot recovery
// ---------------------------------------------------------------------------

/// P-BB-02-6: SIGKILL releases the life lock and leaves a stale record/socket; the next
/// CLI call reports _recovered with the tracked snapshot restored; a crash without any
/// snapshot recovers to a fresh scene; the new daemon holds the lock with a new pid.
#[test]
fn p_bb_02_6_sigkill_stale_state_and_snapshot_recovery() {
    let sb = Sandbox::new("t02-crash").expect("sandbox");

    let mut d = Daemon::start_in(&sb, DaemonOpts::supervised("rec").idle_shutdown(0))
        .expect("supervised daemon");
    let old_pid = d.pid();
    let lock = d.life_lock().to_path_buf();
    let socket = d.socket().to_path_buf();
    assert!(is_flock_held(&lock), "P-BB-02-6 live daemon holds life lock");
    let rec = sb.session_record("rec").expect("record after supervised start");
    assert_eq!(rec.session_id, "rec", "P-BB-02-6: {rec:?}");

    let positions = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    {
        let mut c = d.client().expect("connect supervised daemon");
        c.ok("session.reset", json!({"width": 64, "height": 64, "samples": 2}))
            .expect("reset scene");
        c.ok(
            "mesh.from_buffers",
            json!({"name": "T02Keep", "positions": positions}),
        )
        .expect("add T02Keep");
        let inspect = c
            .ok(
                "scene.inspect",
                json!({"type_filter": "MESH", "name_prefix": "T02Keep", "limit": 10}),
            )
            .expect("inspect T02Keep");
        assert_eq!(
            inspect["objects"].as_array().map(Vec::len),
            Some(1),
            "P-BB-02-6: {inspect}"
        );
    }

    // Save a tracked snapshot through the CLI supervisor.
    let snap_out = sb
        .ba_session("rec", &["snapshot.save", "--json", "{}"])
        .expect("run snapshot.save");
    snap_out.assert_ok("P-BB-02-6 snapshot.save");
    let snap = snap_out.result().expect("snapshot result");
    let snapshot_path = snap["path"].as_str().expect("snapshot path").to_string();
    assert!(
        Path::new(&snapshot_path).is_file(),
        "P-BB-02-6: snapshot file exists: {snapshot_path}"
    );
    let rec = sb.session_record("rec").expect("record with snapshot");
    if let Some(tracked) = &rec.last_snapshot_path {
        assert_eq!(
            tracked,
            &PathBuf::from(snapshot_path.as_str()),
            "P-BB-02-6: a supervisor-tracked snapshot must point at the saved file"
        );
    }

    // Mutate after the snapshot; recovery must restore the snapshot, dropping this object.
    {
        let mut c = d.client().expect("connect supervised daemon");
        c.ok(
            "mesh.from_buffers",
            json!({"name": "T02Extra", "positions": positions}),
        )
        .expect("add T02Extra");
        let inspect = c
            .ok(
                "scene.inspect",
                json!({"type_filter": "MESH", "name_prefix": "T02", "limit": 10}),
            )
            .expect("inspect both");
        assert_eq!(
            inspect["objects"].as_array().map(Vec::len),
            Some(2),
            "P-BB-02-6: both objects before crash: {inspect}"
        );
    }

    // Hard crash: lock is released, process gone, stale record/socket remain.
    d.kill_hard();
    assert!(!is_flock_held(&lock), "P-BB-02-6: SIGKILL releases the life lock");
    wait_until(
        Duration::from_secs(5),
        Duration::from_millis(20),
        "killed daemon process gone",
        || !process_alive(old_pid),
    )
    .expect("P-BB-02-6: killed process gone");
    assert!(
        sb.session_record("rec").is_some(),
        "P-BB-02-6: a SIGKILLed session leaves its stale record for recovery"
    );
    assert!(
        UnixStream::connect(&socket).is_err(),
        "P-BB-02-6: no listener survives SIGKILL on {socket:?}"
    );

    // Next CLI call recovers through the supervisor and restores the snapshot.
    let recover = sb
        .ba_session("rec", &["session.info"])
        .expect("recover session");
    recover.assert_ok("P-BB-02-6 recovered session.info");
    let info = recover.result().expect("recovered info");
    assert_eq!(
        info["_recovered"],
        json!(true),
        "P-BB-02-6: first call after crash reports _recovered: {info}"
    );
    let recovery = &info["_recovery"];
    assert_eq!(
        recovery["restored_snapshot"].as_str(),
        Some(snapshot_path.as_str()),
        "P-BB-02-6: recovery restores the tracked snapshot: {recovery}"
    );
    assert_eq!(
        recovery["restore_error"],
        Value::Null,
        "P-BB-02-6: snapshot restore must not error: {recovery}"
    );
    let new_pid = info["pid"].as_u64().expect("new pid");
    assert_ne!(
        new_pid,
        u64::from(old_pid),
        "P-BB-02-6: recovery starts a new daemon pid"
    );
    assert_eq!(info["session_id"], json!("rec"));
    d.refresh();
    assert_eq!(
        lock_holder_pid(&lock),
        Some(new_pid as u32),
        "P-BB-02-6: recovered daemon holds the life lock"
    );
    {
        let mut c = d.client().expect("connect recovered daemon");
        let kept = c
            .ok(
                "scene.inspect",
                json!({"type_filter": "MESH", "name_prefix": "T02Keep", "limit": 10}),
            )
            .expect("inspect restored keep");
        assert_eq!(
            kept["objects"].as_array().map(Vec::len),
            Some(1),
            "P-BB-02-6: restored snapshot has T02Keep: {kept}"
        );
        let extra = c
            .ok(
                "scene.inspect",
                json!({"type_filter": "MESH", "name_prefix": "T02Extra", "limit": 10}),
            )
            .expect("inspect dropped extra");
        assert_eq!(
            extra["objects"].as_array().map(Vec::len),
            Some(0),
            "P-BB-02-6: restored snapshot dropped T02Extra: {extra}"
        );
        let pong = c.ok("session.ping", json!({})).expect("ping recovered");
        assert_eq!(pong["pid"], json!(new_pid), "P-BB-02-6: {pong}");
    }

    // A second session crashing with no snapshot recovers to a fresh factory scene.
    let mut d2 = Daemon::start_in(&sb, DaemonOpts::supervised("rec2").idle_shutdown(0))
        .expect("supervised daemon 2");
    let old_pid2 = d2.pid();
    {
        let mut c = d2.client().expect("connect rec2");
        c.ok(
            "mesh.from_buffers",
            json!({"name": "T02Lone", "positions": positions}),
        )
        .expect("add T02Lone");
    }
    d2.kill_hard();
    assert!(
        !is_flock_held(d2.life_lock()),
        "P-BB-02-6: rec2 lock released"
    );
    wait_until(
        Duration::from_secs(5),
        Duration::from_millis(20),
        "rec2 killed process gone",
        || !process_alive(old_pid2),
    )
    .expect("P-BB-02-6: rec2 process gone");
    let recover2 = sb
        .ba_session("rec2", &["session.info"])
        .expect("recover rec2");
    recover2.assert_ok("P-BB-02-6 rec2 session.info");
    let info2 = recover2.result().expect("recovered info 2");
    assert_eq!(info2["_recovered"], json!(true), "P-BB-02-6: {info2}");
    assert_eq!(
        info2["_recovery"]["restored_snapshot"],
        Value::Null,
        "P-BB-02-6: a crash with no snapshot restores no snapshot: {info2}"
    );
    let new_pid2 = info2["pid"].as_u64().expect("new pid 2");
    assert_ne!(new_pid2, u64::from(old_pid2), "P-BB-02-6: rec2 new pid");
    d2.refresh();
    {
        let mut c = d2.client().expect("connect rec2 recovered");
        let lone = c
            .ok(
                "scene.inspect",
                json!({"type_filter": "MESH", "name_prefix": "T02Lone", "limit": 10}),
            )
            .expect("inspect rec2");
        assert_eq!(
            lone["objects"].as_array().map(Vec::len),
            Some(0),
            "P-BB-02-6: fresh recovery must not contain T02Lone: {lone}"
        );
    }

    // Clean up both recovered sessions through the CLI.
    for session in ["rec", "rec2"] {
        let out = sb
            .ba_session(session, &["daemon", "stop"])
            .expect("stop recovered session");
        out.assert_ok("P-BB-02-6 stop recovered session");
        assert!(
            wait_lock_gone(
                &life_lock_path(&sb.runtime_dir, session),
                Duration::from_secs(5)
            ),
            "P-BB-02-6: {session} lock released after stop"
        );
    }
}

// ---------------------------------------------------------------------------
// P-BB-02-7: idle shutdown, probe neutrality, work window
// ---------------------------------------------------------------------------

/// P-BB-02-7: with --idle-shutdown 1 the daemon exits about 1 s after real work even while
/// another connection stays open idle and probes (session.ping/config.get) are polled
/// repeatedly; idle_seconds grows monotonically under probes; work resets the window;
/// --idle-shutdown 0 never exits; clean idle exit removes socket/lock/scratch and writes
/// diag clean_exit true.
#[test]
fn p_bb_02_7_idle_shutdown_probe_neutrality_and_work_window() {
    let sb = Sandbox::new("t02-idle").expect("sandbox");

    // Probe-neutral idle shutdown with an open idle connection.
    {
        let mut d = Daemon::start_in(
            &sb,
            DaemonOpts::direct("idle-probe").idle_shutdown(1),
        )
        .expect("idle daemon");
        let pid = d.pid();
        let socket = d.socket().to_path_buf();
        let lock = d.life_lock().to_path_buf();
        let mut c = d.client().expect("connect idle daemon");
        c.set_timeout(Duration::from_secs(5));
        c.ok("session.info", json!({}))
            .expect("session.info starts the idle window");
        let last_work = Instant::now();
        let held = UnixStream::connect(&socket).expect("open idle connection");

        let mut polls = 0usize;
        let mut idle_samples: Vec<f64> = Vec::new();
        wait_until(
            Duration::from_secs(8),
            Duration::from_millis(120),
            "idle shutdown while probes poll",
            || {
                if !is_flock_held(&lock) {
                    return true;
                }
                if let Ok(mut probe) = Client::connect(&socket, None) {
                    probe.set_timeout(Duration::from_secs(2));
                    if let Ok(reply) = probe.call("session.ping", json!({}))
                        && let Ok(v) = reply.expect_ok("P-BB-02-7 probe")
                        && let Some(secs) = v["idle_seconds"].as_f64()
                    {
                        idle_samples.push(secs);
                    }
                    let _ = probe.call("config.get", json!({}));
                    polls += 1;
                }
                !is_flock_held(&lock)
            },
        )
        .expect("P-BB-02-7: probes must not keep an idle daemon alive");
        let elapsed = last_work.elapsed();
        assert!(
            elapsed >= Duration::from_millis(850),
            "P-BB-02-7: daemon exited too early after last work: {elapsed:?}"
        );
        assert!(
            polls >= 2,
            "P-BB-02-7: expected repeated probe polls before idle exit, got {polls}"
        );
        assert!(
            idle_samples.len() >= 2
                && idle_samples.windows(2).all(|w| w[1] + 0.01 >= w[0]),
            "P-BB-02-7: idle_seconds must grow monotonically under probes: {idle_samples:?}"
        );
        assert!(
            idle_samples.iter().any(|s| *s > 0.05),
            "P-BB-02-7: idle_seconds should advance while quiet: {idle_samples:?}"
        );
        drop(c);
        drop(held);
        assert!(
            d.wait_exit(Duration::from_secs(5)),
            "P-BB-02-7: idle daemon exits and is reaped"
        );
        wait_path_gone(&socket, Duration::from_secs(3)).expect("P-BB-02-7 idle socket removed");
        wait_path_gone(&lock, Duration::from_secs(3)).expect("P-BB-02-7 idle lock removed");
        let diag_path = sb.runtime_dir.join("logs").join("idle-probe.diag.json");
        let diag: Value =
            serde_json::from_slice(&fs::read(&diag_path).expect("read idle diag.json"))
                .expect("idle diag JSON");
        assert_eq!(
            diag["clean_exit"],
            json!(true),
            "P-BB-02-7: idle shutdown is a clean exit: {diag}"
        );
        assert_eq!(
            diag["pid"].as_u64(),
            Some(u64::from(pid)),
            "P-BB-02-7 diag pid: {diag}"
        );
        d.finish().expect("P-BB-02-7 idle daemon M-ALL-3");
    }

    // Work resets the idle window.
    {
        let mut d = Daemon::start_in(
            &sb,
            DaemonOpts::direct("idle-work").idle_shutdown(1),
        )
        .expect("work idle daemon");
        let lock = d.life_lock().to_path_buf();
        let mut c = d.client().expect("connect work idle daemon");
        c.set_timeout(Duration::from_secs(5));
        let start = Instant::now();
        let mut last_work = Instant::now();
        while start.elapsed() < Duration::from_millis(1600) {
            c.ok("session.info", json!({}))
                .expect("session.info keeps the session working");
            last_work = Instant::now();
            assert!(
                is_flock_held(&lock),
                "P-BB-02-7: daemon must stay alive while work keeps arriving"
            );
            pause(200);
        }
        assert!(
            is_flock_held(&lock),
            "P-BB-02-7: daemon alive after the work loop"
        );
        drop(c);
        wait_until(
            Duration::from_secs(5),
            Duration::from_millis(40),
            "idle exit after work stops",
            || !is_flock_held(&lock),
        )
        .expect("P-BB-02-7: daemon exits after the last work");
        let quiet = last_work.elapsed();
        assert!(
            quiet >= Duration::from_millis(850),
            "P-BB-02-7: exited prematurely after last work: {quiet:?}"
        );
        assert!(
            d.wait_exit(Duration::from_secs(5)),
            "P-BB-02-7: work idle daemon reaped"
        );
        d.finish().expect("P-BB-02-7 work idle M-ALL-3");
    }

    // --idle-shutdown 0 never exits.
    {
        let mut d = Daemon::start_in(
            &sb,
            DaemonOpts::direct("idle-off").idle_shutdown(0),
        )
        .expect("idle-off daemon");
        let lock = d.life_lock().to_path_buf();
        let mut c = d.client().expect("connect idle-off daemon");
        for _ in 0..4 {
            let _ = c.ok("session.ping", json!({}));
            assert!(
                is_flock_held(&lock),
                "P-BB-02-7: idle shutdown 0 must never exit"
            );
            pause(250);
        }
        drop(c);
        assert!(
            is_flock_held(&lock),
            "P-BB-02-7: idle shutdown 0 stays alive past 1 s"
        );
        d.finish().expect("P-BB-02-7 idle-off M-ALL-3");
    }
}

// ---------------------------------------------------------------------------
// P-BB-02-8 / P-BB-02-11: clean shutdown, scratch hygiene, BAMESH01
// ---------------------------------------------------------------------------

/// P-BB-02-8: session.shutdown answers bye/pid then closes the connection, exits 0,
/// removes socket/lock/session scratch/snapshots, passes M-ALL-3 leak checks, writes diag
/// clean_exit true, and a restart in the same runtime starts a fresh daemon with a new pid
/// and no leftover scene/snapshots. P-BB-02-11: BAMESH01 scratch files round-trip
/// bit-exact and reject corruption; daemon-created scratch objects vanish on clean exit.
#[test]
fn p_bb_02_8_clean_shutdown_m_all_3_and_scratch_hygiene() {
    let sb = Sandbox::new("t02-clean").expect("sandbox");
    let positions = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let verts = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let face_verts = [0i32, 1, 2];
    let face_sizes = [3i32];

    let mut d = Daemon::start_in(&sb, DaemonOpts::direct("clean").idle_shutdown(0))
        .expect("clean daemon");
    let pid = d.pid();
    let socket = d.socket().to_path_buf();
    let lock = d.life_lock().to_path_buf();
    let scratch = sb.runtime_dir.join("scratch").join(format!("clean-{pid}"));
    assert!(
        scratch.is_dir(),
        "P-BB-02-8: session scratch dir exists: {scratch:?}"
    );

    {
        let mut c = d.client().expect("connect clean daemon");
        c.ok(
            "mesh.from_buffers",
            json!({"name": "T02CleanMesh", "positions": positions}),
        )
        .expect("add mesh object");
        let snap = c.ok("snapshot.save", json!({})).expect("snapshot.save");
        let snap_path = PathBuf::from(snap["path"].as_str().expect("snapshot path"));
        assert_eq!(snap["name"], json!("snap-0001"), "P-BB-02-8: {snap}");
        assert!(
            snap_path.starts_with(&scratch),
            "P-BB-02-8: snapshot must live in session scratch: {}",
            snap_path.display()
        );
        assert!(snap_path.is_file(), "P-BB-02-8: snapshot file exists");
        let info = c.ok("session.info", json!({})).expect("session.info");
        assert_eq!(info["pid"], json!(pid), "P-BB-02-8: {info}");
        assert_eq!(info["snapshots_count"], json!(1), "P-BB-02-8: {info}");
    }

    // BAMESH01 binary mesh artifact in the session scratch round-trips and rejects corruption.
    let mesh_path = scratch.join(format!("mesh-t02clean-{pid}.bin"));
    write_bamesh(&mesh_path, &verts, &face_verts, &face_sizes).expect("write BAMESH01");
    let mesh = read_bamesh(&mesh_path).expect("read BAMESH01");
    assert_eq!(mesh.verts, verts, "P-BB-02-11: vertex round-trip");
    assert_eq!(mesh.face_verts, face_verts, "P-BB-02-11: index round-trip");
    assert_eq!(
        mesh.face_sizes, face_sizes,
        "P-BB-02-11: face size round-trip"
    );
    let mut raw_bytes = fs::read(&mesh_path).expect("read raw mesh bytes");
    let last = raw_bytes.len() - 1;
    raw_bytes[last] ^= 0x01;
    let corrupt_path = scratch.join("corrupt-mesh.bin");
    fs::write(&corrupt_path, &raw_bytes).expect("write corrupt mesh");
    assert!(
        read_bamesh(&corrupt_path).is_err(),
        "P-BB-02-11: bit-flipped BAMESH01 must fail checksum validation"
    );
    let truncated_path = scratch.join("truncated-mesh.bin");
    let full = fs::read(&mesh_path).expect("read mesh again");
    fs::write(&truncated_path, &full[..full.len() - 4]).expect("write truncated mesh");
    assert!(
        read_bamesh(&truncated_path).is_err(),
        "P-BB-02-11: truncated BAMESH01 must be rejected"
    );

    // Shutdown over raw socket: answer first, then close the connection.
    let mut stream = raw_stream(&socket);
    let bye = raw_call(
        &mut stream,
        &json!({"id": "shut", "cmd": "session.shutdown", "params": {}, "protocol": PROTOCOL_VERSION}),
    );
    assert_eq!(bye["ok"], json!(true), "P-BB-02-8: {bye}");
    assert_eq!(bye["result"]["bye"], json!(true));
    assert_eq!(bye["result"]["session_id"], json!("clean"));
    assert_eq!(bye["result"]["pid"], json!(pid));
    assert!(
        read_frame(&mut stream).expect("read after shutdown").is_none(),
        "P-BB-02-8: connection closes after session.shutdown"
    );
    drop(stream);

    assert!(
        d.wait_exit(Duration::from_secs(10)),
        "P-BB-02-8: daemon exits after session.shutdown"
    );
    wait_path_gone(&socket, Duration::from_secs(3)).expect("P-BB-02-8 socket removed");
    wait_path_gone(&lock, Duration::from_secs(3)).expect("P-BB-02-8 lock removed");
    wait_path_gone(&scratch, Duration::from_secs(3)).expect("P-BB-02-8 scratch removed");
    assert!(
        d.leaks().is_empty(),
        "P-BB-02-8: clean exit leaks: {:?}",
        d.leaks()
    );
    d.finish().expect("P-BB-02-8 M-ALL-3 finish");
    let diag_path = sb.runtime_dir.join("logs").join("clean.diag.json");
    let diag: Value =
        serde_json::from_slice(&fs::read(&diag_path).expect("read clean diag")).expect("diag JSON");
    assert_eq!(
        diag["clean_exit"],
        json!(true),
        "P-BB-02-8 clean_exit diag: {diag}"
    );

    // Restart: new pid, fresh scene, no snapshots, clean finish again.
    let mut d2 = Daemon::start_in(&sb, DaemonOpts::direct("clean").idle_shutdown(0))
        .expect("restart clean daemon");
    let pid2 = d2.pid();
    assert_ne!(pid2, pid, "P-BB-02-8: restart has a new pid");
    {
        let mut c = d2.client().expect("connect restarted daemon");
        let pong = c.ok("session.ping", json!({})).expect("restart ping");
        assert_eq!(pong["pid"], json!(pid2), "P-BB-02-8: {pong}");
        let info = c.ok("session.info", json!({})).expect("restart info");
        assert_eq!(info["snapshots_count"], json!(0), "P-BB-02-8: {info}");
        assert_eq!(info["dirty"], json!(false), "P-BB-02-8: {info}");
        let inspect = c
            .ok(
                "scene.inspect",
                json!({"type_filter": "MESH", "name_prefix": "T02CleanMesh", "limit": 10}),
            )
            .expect("restart inspect");
        assert_eq!(
            inspect["objects"].as_array().map(Vec::len),
            Some(0),
            "P-BB-02-8: restarted daemon must not carry the old mesh: {inspect}"
        );
    }
    d2.finish().expect("P-BB-02-8 restart M-ALL-3");
}

// ---------------------------------------------------------------------------
// P-BB-02-9 / P-BB-02-10: validate-before-queue, concurrency, slowloris
// ---------------------------------------------------------------------------

/// P-BB-02-9 / P-BB-02-10: slowloris connections and an idle peer never block concurrent
/// clients; a peer EOF during job.wait cancels only the wait, not the job or session;
/// invalid/unknown requests (sync and background) are refused immediately while a job is
/// running and another is queued, without changing queue order; a valid job submitted
/// after the refusals stays behind the queued job.
#[test]
fn p_bb_02_9_validate_before_queue_concurrency_and_slowloris() {
    let sb = Sandbox::new("t02-queue").expect("sandbox");
    let mut d = Daemon::start_in(&sb, DaemonOpts::direct("queue").idle_shutdown(0))
        .expect("queue daemon");
    let socket = d.socket().to_path_buf();
    let mut keeper = d.client().expect("keeper");

    // Slowloris: partial prefix, partial body, and a silent connection held open.
    let mut slow = Vec::new();
    {
        let mut s1 = raw_stream(&socket);
        s1.write_all(&[0, 0]).expect("partial prefix");
        s1.flush().expect("flush");
        slow.push(s1);
    }
    {
        let mut s2 = raw_stream(&socket);
        s2.write_all(&100u32.to_be_bytes()).expect("prefix");
        s2.write_all(b"{\"cm").expect("partial body");
        s2.flush().expect("flush");
        slow.push(s2);
    }
    slow.push(UnixStream::connect(&socket).expect("silent connection"));

    // Concurrent mixed clients all complete while slowloris connections stay open.
    let handles: Vec<_> = (0..8)
        .map(|i| {
            let socket = socket.clone();
            std::thread::spawn(move || -> Result<(), String> {
                let mut c = Client::connect(&socket, None)
                    .map_err(|e| format!("client {i} connect: {e}"))?;
                c.set_timeout(Duration::from_secs(15));
                for n in 0..5usize {
                    c.call("session.ping", json!({}))
                        .map_err(|e| format!("client {i}/{n} ping: {e}"))?
                        .expect_ok("P-BB-02-10")
                        .map_err(|e| format!("client {i}/{n} ping: {e}"))?;
                    if n.is_multiple_of(2) {
                        c.call("config.get", json!({}))
                            .map_err(|e| format!("client {i}/{n} config: {e}"))?
                            .expect_ok("P-BB-02-10")
                            .map_err(|e| format!("client {i}/{n} config: {e}"))?;
                    }
                    c.call("scene.inspect", json!({"limit": 0}))
                        .map_err(|e| format!("client {i}/{n} inspect: {e}"))?
                        .expect_ok("P-BB-02-10")
                        .map_err(|e| format!("client {i}/{n} inspect: {e}"))?;
                }
                Ok(())
            })
        })
        .collect();
    for handle in handles {
        handle
            .join()
            .expect("P-BB-02-10 concurrent thread panicked")
            .expect("P-BB-02-10 concurrent client work");
    }

    // Peer EOF while waiting for a long job cancels only the wait.
    let peer_job = keeper
        .ok(
            "daemon.selftest",
            json!({"steps": 200, "step_ms": 20, "background": true}),
        )
        .expect("submit peer job")["job_id"]
        .as_str()
        .expect("job id")
        .to_string();
    wait_job_state(&mut keeper, &peer_job, "running", Duration::from_secs(10));
    {
        let mut waiting = raw_stream(&socket);
        write_frame(
            &mut waiting,
            &json!({
                "id": "wait-drop",
                "cmd": "job.wait",
                "params": {"job_id": peer_job, "timeout_ms": 60000},
                "protocol": PROTOCOL_VERSION,
            }),
        )
        .expect("write job.wait");
        // Drop the connection while the wait is in flight.
    }
    pause(150);
    let pong = keeper
        .ok("session.ping", json!({}))
        .expect("ping after wait EOF");
    assert_eq!(pong["pong"], json!(true), "P-BB-02-10: {pong}");
    let peer_view = keeper
        .ok("job.status", json!({"job_id": peer_job}))
        .expect("peer job status");
    assert_eq!(
        peer_view["state"],
        json!("running"),
        "P-BB-02-10: dropping job.wait must not cancel the job: {peer_view}"
    );
    let cancel_peer = keeper
        .ok("job.cancel", json!({"job_id": peer_job}))
        .expect("cancel peer job");
    assert_eq!(
        cancel_peer["cancelled"],
        json!(true),
        "P-BB-02-9: {cancel_peer}"
    );
    let peer_final = keeper
        .ok(
            "job.wait",
            json!({"job_id": peer_job, "timeout_ms": 5000}),
        )
        .expect("wait cancelled peer job");
    assert_eq!(
        peer_final["state"],
        json!("cancelled"),
        "P-BB-02-9: {peer_final}"
    );
    assert_eq!(
        peer_final["error"]["code"],
        json!("JOB_CANCELLED"),
        "P-BB-02-9: {peer_final}"
    );

    // Validate-before-queue: blocker running, low queued.
    let blocker = keeper
        .ok(
            "daemon.selftest",
            json!({"steps": 300, "step_ms": 20, "background": true}),
        )
        .expect("submit blocker")["job_id"]
        .as_str()
        .expect("blocker id")
        .to_string();
    wait_job_state(&mut keeper, &blocker, "running", Duration::from_secs(10));
    let low = keeper
        .ok(
            "daemon.selftest",
            json!({"steps": 10, "step_ms": 10, "background": true}),
        )
        .expect("submit low")["job_id"]
        .as_str()
        .expect("low id")
        .to_string();
    let low_view = keeper
        .ok("job.status", json!({"job_id": low}))
        .expect("low status");
    assert_eq!(low_view["state"], json!("queued"), "P-BB-02-9: {low_view}");

    let mut other = Client::connect(&socket, None).expect("second client");
    other.set_timeout(Duration::from_secs(3));
    let invalid_cases: Vec<(&str, Value, ErrorCode)> = vec![
        (
            "scene.no_such_command",
            json!({}),
            ErrorCode::UnknownCommand,
        ),
        (
            "session.reset",
            json!({"width": "wide"}),
            ErrorCode::ValidationError,
        ),
        (
            "session.reset",
            json!({"no_such_param": 1}),
            ErrorCode::ValidationError,
        ),
        (
            "config.set",
            json!({"gpu_slots": 999}),
            ErrorCode::ValidationError,
        ),
    ];
    for (cmd, params, code) in &invalid_cases {
        let started = Instant::now();
        other
            .err("P-BB-02-9", cmd, params.clone(), *code)
            .unwrap_or_else(|e| panic!("P-BB-02-9 {cmd} {params}: {e}"));
        assert!(
            started.elapsed() < Duration::from_millis(1000),
            "P-BB-02-9: {cmd} waited for the queue: {:?}",
            started.elapsed()
        );
        let mut bg = params.clone();
        bg["background"] = json!(true);
        let started = Instant::now();
        other
            .err("P-BB-02-9", cmd, bg, *code)
            .unwrap_or_else(|e| panic!("P-BB-02-9 background {cmd}: {e}"));
        assert!(
            started.elapsed() < Duration::from_millis(1000),
            "P-BB-02-9: background {cmd} waited for the queue: {:?}",
            started.elapsed()
        );
    }
    let still_running = keeper
        .ok("job.status", json!({"job_id": blocker}))
        .expect("blocker still running");
    assert_eq!(
        still_running["state"],
        json!("running"),
        "P-BB-02-9: refusals must be answered while the blocker is still running: {still_running}"
    );
    let still_queued = keeper
        .ok("job.status", json!({"job_id": low}))
        .expect("low still queued");
    assert_eq!(
        still_queued["state"],
        json!("queued"),
        "P-BB-02-9: {still_queued}"
    );

    // A valid job submitted after the refusals keeps its place behind the queued job.
    let third = keeper
        .ok(
            "daemon.selftest",
            json!({"steps": 5, "step_ms": 10, "background": true}),
        )
        .expect("submit third")["job_id"]
        .as_str()
        .expect("third id")
        .to_string();
    let queued = keeper
        .ok("job.list", json!({"state": "queued"}))
        .expect("queued list");
    let queued_jobs = queued["jobs"].as_array().expect("jobs array");
    assert_eq!(queued_jobs.len(), 2, "P-BB-02-9 queued: {queued}");
    let low_row = queued_jobs
        .iter()
        .find(|j| j["job_id"] == low.as_str())
        .expect("low queued row");
    let third_row = queued_jobs
        .iter()
        .find(|j| j["job_id"] == third.as_str())
        .expect("third queued row");
    assert_eq!(low_row["queue_position"], json!(0), "P-BB-02-9: {low_row}");
    assert_eq!(
        third_row["queue_position"],
        json!(1),
        "P-BB-02-9: {third_row}"
    );

    keeper
        .ok("job.cancel", json!({"job_id": blocker}))
        .expect("cancel blocker");
    let blocker_final = keeper
        .ok(
            "job.wait",
            json!({"job_id": blocker, "timeout_ms": 5000}),
        )
        .expect("wait blocker terminal");
    assert_eq!(
        blocker_final["state"],
        json!("cancelled"),
        "P-BB-02-9: {blocker_final}"
    );
    for job in [&low, &third] {
        let done = keeper
            .ok("job.wait", json!({"job_id": job, "timeout_ms": 10000}))
            .expect("wait valid job");
        assert_eq!(done["state"], json!("succeeded"), "P-BB-02-9: {done}");
    }

    for rejected in ["scene.no_such_command", "session.reset", "config.set"] {
        let list = keeper
            .ok("job.list", json!({"cmd": rejected, "limit": 1000}))
            .expect("job.list rejected cmd");
        assert_eq!(
            list["count"],
            json!(0),
            "P-BB-02-9: rejected {rejected} must not create jobs: {list}"
        );
    }
    let all_jobs = keeper
        .ok("job.list", json!({"limit": 1000}))
        .expect("job.list all");
    assert_eq!(
        all_jobs["total"],
        json!(4),
        "P-BB-02-9: only the four valid selftest jobs exist: {all_jobs}"
    );

    let bye = keeper
        .ok("session.shutdown", json!({}))
        .expect("shutdown queue daemon");
    assert_eq!(bye["bye"], json!(true));
    drop(keeper);
    drop(other);
    drop(slow);
    assert!(
        d.wait_exit(Duration::from_secs(10)),
        "P-BB-02-9: queue daemon exits"
    );
    d.finish().expect("P-BB-02-9 M-ALL-3");
}

// ---------------------------------------------------------------------------
// P-BB-02-11: mesh.from_buffers PBT
// ---------------------------------------------------------------------------

/// P-BB-02-11 (PBT): valid triangle-soup buffers produce the exact vertex/triangle counts
/// and bounds and one visible object; malformed buffers are refused with VALIDATION_ERROR
/// without changing the scene.
#[test]
fn p_bb_02_11_mesh_from_buffers_geometry_pbt() {
    let sb = Sandbox::new("t02-mesh-pbt").expect("sandbox");
    let mut d = Daemon::start_in(&sb, DaemonOpts::direct("mesh-pbt").idle_shutdown(0))
        .expect("daemon");
    let socket = d.socket().to_path_buf();
    bb_property(
        "P-BB-02-11",
        8,
        gens::tuple((
            gens::i32_range(-4..=4),
            gens::i32_range(-4..=4),
            gens::i32_range(-4..=4),
            gens::u32_range(1..=4),
        )),
        |_cx, (x, y, z, ntri)| {
            let ntri = ntri as usize;
            let mut positions: Vec<f32> = Vec::new();
            let mut lo = [f32::INFINITY; 3];
            let mut hi = [f32::NEG_INFINITY; 3];
            for t in 0..ntri {
                for v in 0..3 {
                    let p = [
                        x as f32 + t as f32,
                        y as f32 + v as f32,
                        z as f32 - t as f32,
                    ];
                    for i in 0..3 {
                        lo[i] = lo[i].min(p[i]);
                        hi[i] = hi[i].max(p[i]);
                    }
                    positions.extend_from_slice(&p);
                }
            }
            let mut c = match Client::connect(&socket, None) {
                Ok(c) => c,
                Err(e) => {
                    prop_assert!(false, "P-BB-02-11 connect: {e}");
                    return;
                }
            };
            let reset = match c.ok(
                "session.reset",
                json!({"width": 64, "height": 64, "samples": 1}),
            ) {
                Ok(v) => v,
                Err(e) => {
                    prop_assert!(false, "P-BB-02-11 reset: {e}");
                    return;
                }
            };
            prop_assert_eq!(
                reset["object_count"].as_u64(),
                Some(0),
                "P-BB-02-11 reset"
            );
            let mesh = match c.ok(
                "mesh.from_buffers",
                json!({"name": "T02Mesh", "positions": positions.clone()}),
            ) {
                Ok(v) => v,
                Err(e) => {
                    prop_assert!(false, "P-BB-02-11 mesh.from_buffers: {e}");
                    return;
                }
            };
            prop_assert_eq!(
                mesh["vertices"].as_u64(),
                Some((3 * ntri) as u64),
                "P-BB-02-11 vertices"
            );
            prop_assert_eq!(
                mesh["triangles"].as_u64(),
                Some(ntri as u64),
                "P-BB-02-11 triangles"
            );
            prop_assert_eq!(
                mesh["has_normals"].as_bool(),
                Some(false),
                "P-BB-02-11 has_normals"
            );
            for i in 0..3 {
                let got_lo = mesh["bounds_min"][i].as_f64().unwrap_or(f64::NAN);
                let got_hi = mesh["bounds_max"][i].as_f64().unwrap_or(f64::NAN);
                prop_assert!(
                    (got_lo - f64::from(lo[i])).abs() < 1e-4,
                    "P-BB-02-11 bounds_min[{i}] got {got_lo} expected {}",
                    lo[i]
                );
                prop_assert!(
                    (got_hi - f64::from(hi[i])).abs() < 1e-4,
                    "P-BB-02-11 bounds_max[{i}] got {got_hi} expected {}",
                    hi[i]
                );
            }
            let inspect = match c.ok(
                "scene.inspect",
                json!({"type_filter": "MESH", "name_prefix": "T02Mesh", "limit": 10}),
            ) {
                Ok(v) => v,
                Err(e) => {
                    prop_assert!(false, "P-BB-02-11 inspect: {e}");
                    return;
                }
            };
            let objects = inspect["objects"].as_array().cloned().unwrap_or_default();
            prop_assert_eq!(objects.len(), 1, "P-BB-02-11 objects: {inspect}");
            prop_assert_eq!(
                objects[0]["name"].as_str(),
                Some("T02Mesh"),
                "P-BB-02-11 name"
            );
            prop_assert_eq!(
                objects[0]["type"].as_str(),
                Some("MESH"),
                "P-BB-02-11 type"
            );

            // Invalid buffers are refused without mutating the scene.
            let bad_positions = positions[..positions.len() - 1].to_vec();
            let bad = match c.call(
                "mesh.from_buffers",
                json!({"name": "T02Bad", "positions": bad_positions}),
            ) {
                Ok(reply) => {
                    match reply.expect_err("P-BB-02-11 bad positions", ErrorCode::ValidationError) {
                        Ok(body) => body,
                        Err(e) => {
                            prop_assert!(false, "P-BB-02-11 bad positions error: {e}");
                            return;
                        }
                    }
                }
                Err(e) => {
                    prop_assert!(false, "P-BB-02-11 bad positions call: {e}");
                    return;
                }
            };
            prop_assert!(
                !bad.message.trim().is_empty(),
                "P-BB-02-11 validation message"
            );
            let overlap = match c.call(
                "mesh.from_buffers",
                json!({"name": "T02Overlap", "positions": positions.clone(), "indices": [0, 0, 1]}),
            ) {
                Ok(reply) => {
                    match reply.expect_err("P-BB-02-11 overlap", ErrorCode::ValidationError) {
                        Ok(body) => body,
                        Err(e) => {
                            prop_assert!(false, "P-BB-02-11 overlap error: {e}");
                            return;
                        }
                    }
                }
                Err(e) => {
                    prop_assert!(false, "P-BB-02-11 overlap call: {e}");
                    return;
                }
            };
            prop_assert!(
                !overlap.message.trim().is_empty(),
                "P-BB-02-11 overlap message"
            );
            let after = match c.ok(
                "scene.inspect",
                json!({"type_filter": "MESH", "name_prefix": "T02", "limit": 50}),
            ) {
                Ok(v) => v,
                Err(e) => {
                    prop_assert!(false, "P-BB-02-11 inspect after bad: {e}");
                    return;
                }
            };
            let names: Vec<&str> = after["objects"]
                .as_array()
                .map(|rows| rows.iter().filter_map(|r| r["name"].as_str()).collect())
                .unwrap_or_default();
            prop_assert_eq!(
                names,
                vec!["T02Mesh"],
                "P-BB-02-11 scene changed after invalid mesh"
            );
        },
    )
    .check();
    d.finish().expect("P-BB-02-11 M-ALL-3");
}

// ---------------------------------------------------------------------------
// P-BB-02-12: config persistence over socket
// ---------------------------------------------------------------------------

/// P-BB-02-12: config.get reflects file + defaults + unknown keys; config.set without
/// persist is session-scoped and leaves the file byte-identical; persist:true merges only
/// the named keys (preserving unrelated/unknown keys, mode 0600); concurrent persists do
/// not lose keys; external file edits are picked up live while session-only keys stay;
/// invalid keys and host policy keys are refused.
#[test]
fn p_bb_02_12_config_socket_persistence() {
    let sb = Sandbox::with_opts(
        "t02-config",
        SandboxOpts {
            explicit_config: true,
            ..SandboxOpts::default()
        },
    )
    .expect("sandbox");
    let cfg_path = sb.config_file.clone().expect("explicit config path");
    fs::write(
        &cfg_path,
        b"{\n  \"gpu_min_free_mib\": 4000,\n  \"future_key\": {\"kept\": true}\n}\n",
    )
    .expect("write initial config");
    let cfg_str = cfg_path.to_string_lossy().into_owned();

    let mut d = Daemon::start_in(&sb, DaemonOpts::direct("cfg").idle_shutdown(0))
        .expect("config daemon");
    let socket = d.socket().to_path_buf();
    let mut c = Client::connect(&socket, None).expect("connect config daemon");

    let get = c.ok("config.get", json!({})).expect("config.get");
    assert_eq!(
        get["path"].as_str(),
        Some(cfg_str.as_str()),
        "P-BB-02-12: {get}"
    );
    assert_eq!(get["exists"], json!(true), "P-BB-02-12: {get}");
    assert_eq!(
        get["config"]["gpu_min_free_mib"],
        json!(4000),
        "P-BB-02-12: {get}"
    );
    assert_eq!(
        get["config"]["idle_shutdown_secs"],
        json!(600),
        "P-BB-02-12: {get}"
    );
    assert_eq!(
        get["defaults"]["idle_shutdown_secs"],
        json!(600),
        "P-BB-02-12: {get}"
    );
    assert_eq!(get["defaults"]["gpu_slots"], json!(2), "P-BB-02-12: {get}");
    assert!(
        get["unknown_keys"]
            .as_array()
            .is_some_and(|a| a.iter().any(|v| v.as_str() == Some("future_key"))),
        "P-BB-02-12 unknown_keys: {get}"
    );

    let original = fs::read(&cfg_path).expect("read original config");
    let flat = c
        .ok("config.set", json!({"log_level": "debug"}))
        .expect("config.set session-scoped");
    assert_eq!(flat["persisted"], json!(false), "P-BB-02-12: {flat}");
    assert_eq!(
        flat["config"]["log_level"],
        json!("debug"),
        "P-BB-02-12: {flat}"
    );
    assert_eq!(
        fs::read(&cfg_path).expect("read config after non-persist"),
        original,
        "P-BB-02-12: config.set without persist must leave the file byte-identical"
    );

    let persisted = c
        .ok(
            "config.set",
            json!({"default_timeout_ms": 1800000, "persist": true}),
        )
        .expect("config.set persist");
    assert_eq!(
        persisted["persisted"],
        json!(true),
        "P-BB-02-12: {persisted}"
    );
    assert_eq!(
        persisted["config"]["default_timeout_ms"],
        json!(1800000),
        "P-BB-02-12: {persisted}"
    );
    let updated: Vec<&str> = persisted["updated"]
        .as_array()
        .expect("updated array")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert_eq!(
        updated,
        vec!["default_timeout_ms"],
        "P-BB-02-12: {persisted}"
    );
    let on_disk: Value =
        serde_json::from_slice(&fs::read(&cfg_path).expect("read persisted config")).expect("JSON");
    assert_eq!(
        on_disk["default_timeout_ms"],
        json!(1800000),
        "P-BB-02-12: {on_disk}"
    );
    assert_eq!(
        on_disk["gpu_min_free_mib"],
        json!(4000),
        "P-BB-02-12: {on_disk}"
    );
    assert_eq!(
        on_disk["future_key"],
        json!({"kept": true}),
        "P-BB-02-12: {on_disk}"
    );
    assert_eq!(
        on_disk.as_object().map(serde_json::Map::len),
        Some(3),
        "P-BB-02-12: persist must only add the named key: {on_disk}"
    );
    assert_eq!(mode(&cfg_path), 0o600, "P-BB-02-12: config file mode 0600");

    // Two clients persisting different keys concurrently: neither write is lost.
    let handles: Vec<_> = [("gpu_slots", json!(3)), ("render_stall_secs", json!(240))]
        .into_iter()
        .map(|(key, value)| {
            let socket = socket.clone();
            std::thread::spawn(move || -> Result<(), String> {
                let mut c = Client::connect(&socket, None).map_err(|e| e.to_string())?;
                let res = c
                    .call("config.set", json!({(key): value, "persist": true}))
                    .map_err(|e| e.to_string())?
                    .expect_ok("P-BB-02-12")
                    .map_err(|e| e.to_string())?;
                if res["persisted"] != json!(true) {
                    return Err(format!("persist failed: {res}"));
                }
                Ok(())
            })
        })
        .collect();
    for h in handles {
        h.join()
            .expect("persist thread")
            .expect("concurrent persist");
    }
    let on_disk: Value =
        serde_json::from_slice(&fs::read(&cfg_path).expect("read merged config")).expect("JSON");
    assert_eq!(on_disk["gpu_slots"], json!(3), "P-BB-02-12: {on_disk}");
    assert_eq!(
        on_disk["render_stall_secs"],
        json!(240),
        "P-BB-02-12: {on_disk}"
    );
    assert_eq!(
        on_disk["default_timeout_ms"],
        json!(1800000),
        "P-BB-02-12: {on_disk}"
    );
    assert_eq!(
        on_disk["gpu_min_free_mib"],
        json!(4000),
        "P-BB-02-12: {on_disk}"
    );
    assert_eq!(
        on_disk["future_key"],
        json!({"kept": true}),
        "P-BB-02-12: {on_disk}"
    );

    // External edit picked up live; session-only log_level survives; unknown keys named.
    let mut edited = on_disk.clone();
    edited["gpu_min_free_mib"] = json!(2500);
    edited["log_level"] = json!("warn");
    fs::write(
        &cfg_path,
        serde_json::to_vec_pretty(&edited).expect("encode config"),
    )
    .expect("write externally edited config");
    let seen = wait_until_some(
        Duration::from_secs(8),
        Duration::from_millis(50),
        "daemon reloads externally edited config",
        || {
            let live = c.ok("config.get", json!({})).ok()?;
            (live["config"]["gpu_min_free_mib"] == json!(2500)).then_some(live)
        },
    )
    .expect("P-BB-02-12: daemon never read the edited file");
    assert_eq!(
        seen["config"]["log_level"],
        json!("debug"),
        "P-BB-02-12: session-only key must outlive file changes: {seen}"
    );
    edited["gpu_min_free_mib"] = json!(2600);
    edited["removed_key"] = json!(900000);
    fs::write(
        &cfg_path,
        serde_json::to_vec_pretty(&edited).expect("encode config 2"),
    )
    .expect("write second edit");
    let seen = wait_until_some(
        Duration::from_secs(8),
        Duration::from_millis(50),
        "daemon reloads second config edit",
        || {
            let live = c.ok("config.get", json!({})).ok()?;
            (live["config"]["gpu_min_free_mib"] == json!(2600)).then_some(live)
        },
    )
    .expect("P-BB-02-12: daemon never read the second edit");
    let unknowns: Vec<&str> = seen["unknown_keys"]
        .as_array()
        .expect("unknown_keys")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(
        unknowns.contains(&"future_key") && unknowns.contains(&"removed_key"),
        "P-BB-02-12 unknown_keys: {unknowns:?} in {seen}"
    );

    // Invalid keys and host policy keys are rejected without touching the file.
    let before_bad = fs::read(&cfg_path).expect("read config before invalid sets");
    for (cmd, params) in [
        ("config.set", json!({"gpu_slots": 999})),
        ("config.set", json!({"max_gpu_sessions": 2})),
        ("config.set", json!({"values": {"gpu_slots": 1}})),
        ("config.set", json!({"key": "gpu_slots", "value": 1})),
    ] {
        c.err("P-BB-02-12", cmd, params, ErrorCode::ValidationError)
            .unwrap_or_else(|e| panic!("P-BB-02-12 {cmd}: {e}"));
    }
    assert_eq!(
        fs::read(&cfg_path).expect("read config after invalid sets"),
        before_bad,
        "P-BB-02-12: refused config.set calls must leave the file untouched"
    );

    let bye = c
        .ok("session.shutdown", json!({}))
        .expect("shutdown config daemon");
    assert_eq!(bye["bye"], json!(true));
    drop(c);
    assert!(d.wait_exit(Duration::from_secs(10)), "P-BB-02-12 exits");
    d.finish().expect("P-BB-02-12 M-ALL-3");
}

/// P-BB-02-12 (PBT): config.set persist:true merges exactly the generated key/value into
/// the config file, preserving every other key, while persist:false leaves the file
/// byte-identical and the file mode becomes 0600.
#[test]
fn p_bb_02_12_config_persist_merge_pbt() {
    let sb = Sandbox::with_opts(
        "t02-cfg-pbt",
        SandboxOpts {
            explicit_config: true,
            ..SandboxOpts::default()
        },
    )
    .expect("sandbox");
    let cfg_path = sb.config_file.clone().expect("explicit config path");
    fs::write(
        &cfg_path,
        b"{\n  \"gpu_min_free_mib\": 4000,\n  \"future_key\": {\"kept\": true}\n}\n",
    )
    .expect("write base config");
    let mut d = Daemon::start_in(&sb, DaemonOpts::direct("cfg-pbt").idle_shutdown(0))
        .expect("config pbt daemon");
    let socket = d.socket().to_path_buf();
    bb_property("P-BB-02-12", 8, gens::u8_range(0..=3), |_cx, idx| {
        let (key, value) = match idx {
            0 => ("log_level", json!("debug")),
            1 => ("default_timeout_ms", json!(1800000)),
            2 => ("render_stall_secs", json!(120)),
            _ => ("file_rollback_max_bytes", json!(1048576)),
        };
        let before = match fs::read(&cfg_path) {
            Ok(b) => b,
            Err(e) => {
                prop_assert!(false, "P-BB-02-12 read before: {e}");
                return;
            }
        };
        let before_obj: serde_json::Map<String, Value> = match serde_json::from_slice(&before) {
            Ok(map) => map,
            Err(e) => {
                prop_assert!(false, "P-BB-02-12 parse before: {e}");
                return;
            }
        };
        let mut c = match Client::connect(&socket, None) {
            Ok(c) => c,
            Err(e) => {
                prop_assert!(false, "P-BB-02-12 connect: {e}");
                return;
            }
        };
        let flat = match c.ok("config.set", json!({(key): value, "persist": false})) {
            Ok(v) => v,
            Err(e) => {
                prop_assert!(false, "P-BB-02-12 session config.set: {e}");
                return;
            }
        };
        prop_assert_eq!(
            flat["persisted"].as_bool(),
            Some(false),
            "P-BB-02-12 flat persist flag"
        );
        prop_assert_eq!(&flat["config"][key], &value, "P-BB-02-12 flat config");
        match fs::read(&cfg_path) {
            Ok(after_flat) => prop_assert_eq!(
                after_flat,
                before.clone(),
                "P-BB-02-12 persist:false must leave the file byte-identical"
            ),
            Err(e) => prop_assert!(false, "P-BB-02-12 read after flat: {e}"),
        }
        let merged = match c.ok("config.set", json!({(key): value, "persist": true})) {
            Ok(v) => v,
            Err(e) => {
                prop_assert!(false, "P-BB-02-12 persist config.set: {e}");
                return;
            }
        };
        prop_assert_eq!(
            merged["persisted"].as_bool(),
            Some(true),
            "P-BB-02-12 persist flag"
        );
        prop_assert_eq!(&merged["config"][key], &value, "P-BB-02-12 merged config");
        let updated = merged["updated"].as_array().cloned().unwrap_or_default();
        prop_assert!(
            updated.iter().any(|v| v.as_str() == Some(key)),
            "P-BB-02-12 updated={updated:?} missing {key}"
        );
        let after_bytes = match fs::read(&cfg_path) {
            Ok(b) => b,
            Err(e) => {
                prop_assert!(false, "P-BB-02-12 read after persist: {e}");
                return;
            }
        };
        let after_obj: serde_json::Map<String, Value> = match serde_json::from_slice(&after_bytes) {
            Ok(map) => map,
            Err(e) => {
                prop_assert!(false, "P-BB-02-12 parse after: {e}");
                return;
            }
        };
        for (k, v) in &before_obj {
            if k != key {
                prop_assert_eq!(
                    after_obj.get(k),
                    Some(v),
                    "P-BB-02-12 persist dropped or changed unrelated key {k}"
                );
            }
        }
        prop_assert_eq!(
            after_obj.get(key),
            Some(&value),
            "P-BB-02-12 merged file value"
        );
        let expected_len = before_obj.len() + usize::from(!before_obj.contains_key(key));
        prop_assert_eq!(
            after_obj.len(),
            expected_len,
            "P-BB-02-12 merged key count"
        );
        match fs::metadata(&cfg_path) {
            Ok(meta) => prop_assert_eq!(
                meta.permissions().mode() & 0o777,
                0o600,
                "P-BB-02-12 config file must be 0600"
            ),
            Err(e) => prop_assert!(false, "P-BB-02-12 mode: {e}"),
        }
    })
    .check();
    d.finish().expect("P-BB-02-12 PBT M-ALL-3");
}

// ---------------------------------------------------------------------------
// P-BB-02-14: SIGTERM behavior
// ---------------------------------------------------------------------------

/// P-BB-02-14: SIGTERM terminates the daemon and releases its life lock (without assuming
/// the socket or record is unlinked, which differs between implementations); the next
/// start recovers cleanly with a new pid and a clean M-ALL-3 stop.
#[test]
fn p_bb_02_14_sigterm_exit_lock_release_and_restart() {
    let sb = Sandbox::new("t02-sigterm").expect("sandbox");
    let mut d = Daemon::start_in(&sb, DaemonOpts::supervised("term").idle_shutdown(0))
        .expect("supervised daemon");
    let old_pid = d.pid();
    let lock = d.life_lock().to_path_buf();
    assert!(is_flock_held(&lock), "P-BB-02-14: daemon holds the life lock");
    assert!(
        fs::symlink_metadata(d.socket()).is_ok(),
        "P-BB-02-14: socket exists while running"
    );

    assert!(
        d.signal(libc::SIGTERM),
        "P-BB-02-14: SIGTERM delivered to the lock holder"
    );
    assert!(
        wait_lock_gone(&lock, Duration::from_secs(10)),
        "P-BB-02-14: SIGTERM must release the life lock"
    );
    wait_until(
        Duration::from_secs(10),
        Duration::from_millis(20),
        "daemon process gone after SIGTERM",
        || !process_alive(old_pid),
    )
    .expect("P-BB-02-14: SIGTERM terminates the daemon process");

    // Next start recovers from whatever stale files SIGTERM left behind.
    let start = sb
        .ba_session("term", &["daemon", "start"])
        .expect("restart after SIGTERM");
    start.assert_ok("P-BB-02-14 restart");
    let status = start.result().expect("restart status");
    assert_eq!(status["session_id"], json!("term"), "P-BB-02-14: {status}");
    assert_eq!(status["running"], json!(true), "P-BB-02-14: {status}");
    let new_pid = status["pid"].as_u64().expect("new pid");
    assert_ne!(
        new_pid,
        u64::from(old_pid),
        "P-BB-02-14: restart starts a new daemon"
    );
    assert!(
        is_flock_held(&lock),
        "P-BB-02-14: restarted daemon holds the life lock"
    );
    assert_eq!(
        lock_holder_pid(&lock),
        Some(new_pid as u32),
        "P-BB-02-14: lock holder matches reported pid"
    );

    d.refresh();
    {
        let mut c = d.client().expect("connect restarted daemon");
        let pong = c.ok("session.ping", json!({})).expect("ping after restart");
        assert_eq!(pong["pid"], json!(new_pid), "P-BB-02-14: {pong}");
        assert_eq!(pong["session_id"], json!("term"), "P-BB-02-14: {pong}");
    }

    d.finish()
        .expect("P-BB-02-14: clean stop after SIGTERM recovery M-ALL-3");
}

// ---------------------------------------------------------------------------
// P-BB-02-15 (GPU): idle shutdown releases a GPU daemon
// ---------------------------------------------------------------------------

/// P-BB-02-15 (GPU): a GPU-enabled daemon answers ping with gpu.enabled true and
/// session.ping init_gpu=true warms the renderer; with --idle-shutdown 2 it exits on its
/// own, removes its socket/lock, and can be restarted cleanly.
#[test]
#[ignore = "gpu"]
fn gpu_p_bb_02_15_idle_shutdown_releases_gpu_renderer() {
    require_gpu("P-BB-02-15");
    let sb = Sandbox::new_gpu("t02-gpu-idle").expect("gpu sandbox");
    let mut d = Daemon::start_in(
        &sb,
        DaemonOpts::direct("gpu-idle")
            .gpu(true)
            .idle_shutdown(2),
    )
    .expect("gpu daemon");
    let socket = d.socket().to_path_buf();
    let lock = d.life_lock().to_path_buf();
    {
        let mut c = d.client().expect("connect gpu daemon");
        let ping = c.ok("session.ping", json!({})).expect("gpu ping");
        assert_eq!(ping["gpu"]["enabled"], json!(true), "P-BB-02-15: {ping}");
        let warm = c
            .ok("session.ping", json!({"init_gpu": true}))
            .expect("warm gpu renderer");
        assert_eq!(
            warm["gpu"]["enabled"],
            json!(true),
            "P-BB-02-15 warmed: {warm}"
        );
    }
    assert!(
        d.wait_exit(Duration::from_secs(12)),
        "P-BB-02-15: GPU daemon must idle-exit and reap"
    );
    wait_path_gone(&socket, Duration::from_secs(3)).expect("P-BB-02-15 socket removed");
    wait_path_gone(&lock, Duration::from_secs(3)).expect("P-BB-02-15 lock removed");

    let mut d2 = Daemon::start_in(&sb, DaemonOpts::direct("gpu-idle").gpu(true))
        .expect("restart gpu daemon");
    d2.ping().expect("P-BB-02-15 restart ping");
    d2.finish().expect("P-BB-02-15 restart M-ALL-3");
}
