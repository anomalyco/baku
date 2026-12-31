//! T21 MBT model: modern/stateless MCP pooled sessions over a real `ba mcp` stdio
//! process. Covers named worker reuse, lazy pending resets, keyed replay/clash,
//! materialization, session_list, shutdown cleanup and strict no-duplicate-workers.
//!
//! Primary ID: bb_t21_mcp_rpc_watch (M-BB-21-1). Planted bug: `pooled-key-replay`
//! drops `request_key` on retried keyed resets, so the SUT allocates a second
//! session instead of replaying the first receipt; the model detects the session
//! mismatch and the worker-count check catches any leaked worker.

use ba_tear_bb::locks::{is_flock_held, life_lock_path, lock_holder_pid, session_record_path};
use ba_tear_bb::{AppTest, Choice, Ctx, McpClient, Sandbox, gpu_enabled, test};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::time::Duration;
use tear_host::{ErasedTest, Failure, TestInfo, g};

const BUG: &str = "pooled-key-replay";

// ---------------------------------------------------------------------------
// Model state
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct SessionModel {
    pending: bool,
    pid: Option<u32>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct KeyModel {
    kind: String,
    name: Option<String>,
    width: i64,
    session: String,
    closed: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct Model {
    #[serde(default)]
    sessions: BTreeMap<String, SessionModel>,
    #[serde(default)]
    keys: BTreeMap<String, KeyModel>,
    #[serde(default)]
    anon_seq: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
enum Op {
    ResetNamed {
        name: String,
        width: i64,
        #[serde(default)]
        key: Option<String>,
    },
    ResetAnon {
        width: i64,
        key: String,
    },
    Inspect {
        name: String,
    },
    Shutdown {
        name: String,
    },
    List,
}

struct App {
    // Declared before the sandbox so the MCP child is torn down before the
    // sandbox kills its daemons and removes the isolated roots.
    mcp: Option<McpClient>,
    sb: Sandbox,
}

fn modern_meta() -> Value {
    json!({
        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientCapabilities": {},
        "io.modelcontextprotocol/clientInfo": {"name": "ba-tear-bb-mbt", "version": "0.1.0"}
    })
}

fn ok_value(res: &Value, name: &str) -> Result<Value, Failure> {
    if res["isError"].as_bool() == Some(true) {
        return Err(Failure::assert(
            name,
            format!("unexpected tool error: {res}"),
        ));
    }
    let value = res.get("structuredContent").cloned().unwrap_or(Value::Null);
    if value.is_null() {
        return Err(Failure::assert(
            name,
            format!("missing structuredContent: {res}"),
        ));
    }
    Ok(value)
}

fn err_value(res: &Value, name: &str) -> Result<Value, Failure> {
    if res["isError"].as_bool() != Some(true) {
        return Err(Failure::assert(
            name,
            format!("expected tool error, got: {res}"),
        ));
    }
    Ok(res.get("structuredContent").cloned().unwrap_or(Value::Null))
}

fn expect_code(err: &Value, code: &str, name: &str) -> Result<(), Failure> {
    let got = err["code"].as_str().unwrap_or("");
    if got != code {
        return Err(Failure::mismatch(name, code, got));
    }
    Ok(())
}

fn read_live_pid(sb: &Sandbox, name: &str) -> Option<u32> {
    lock_holder_pid(&life_lock_path(&sb.runtime_dir, name))
}

fn wait_session_gone(sb: &Sandbox, name: &str, prop: &str) -> Result<(), Failure> {
    let record = session_record_path(&sb.runtime_dir, name);
    let lock = life_lock_path(&sb.runtime_dir, name);
    ba_tear_bb::wait_until(
        Duration::from_secs(15),
        Duration::from_millis(25),
        "session gone",
        || !record.exists() && !lock.exists() && !is_flock_held(&lock),
    )
    .map_err(|e| Failure::assert(prop, format!("session {name} not cleaned up: {e:#}")))
}

impl App {
    fn call(&mut self, name: &str, arguments: Value) -> Result<Value, Failure> {
        let mcp = self
            .mcp
            .as_mut()
            .ok_or_else(|| Failure::assert("M-BB-21-1@closed", "mcp process already closed"))?;
        let params = json!({
            "name": name,
            "arguments": arguments,
            "_meta": modern_meta()
        });
        let resp = mcp
            .request("tools/call", params)
            .map_err(|e| Failure::assert("M-BB-21-1@protocol", format!("{name}: {e}")))?;
        if let Some(err) = resp.get("error") {
            return Err(Failure::assert(
                "M-BB-21-1@protocol",
                format!("{name}: protocol error {err}"),
            ));
        }
        Ok(resp["result"].clone())
    }
}

// ---------------------------------------------------------------------------
// AppTest
// ---------------------------------------------------------------------------

struct McpPooledModel;

impl AppTest for McpPooledModel {
    type App = App;
    type Action = Op;
    type Reply = Value;
    type State = Model;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "bb_t21_mcp_rpc_watch".into(),
            description: Some(
                "M-BB-21-1: modern MCP pooled sessions, lazy pending resets, keyed replay, worker reuse, shutdown and leak checks".into(),
            ),
            max_steps: Some(8),
            bug: Some(BUG.into()),
            ..Default::default()
        }
    }

    fn open(&self, _ctx: &mut Ctx<Model>) -> Result<App, Failure> {
        let sb = Sandbox::new("t21-mbt")
            .map_err(|e| Failure::assert("M-BB-21-1@setup", format!("{e:#}")))?;
        let mut cmd = sb.ba_cmd();
        cmd.args(["mcp", "--session", "pooled"]);
        let mcp = McpClient::spawn(cmd)
            .map_err(|e| Failure::assert("M-BB-21-1@setup", format!("spawn ba mcp: {e:#}")))?;
        Ok(App { mcp: Some(mcp), sb })
    }

    fn choices(&self, _app: &App, _ctx: &Ctx<Model>) -> Vec<Choice<Op>> {
        vec![
            Choice::generated(
                "reset_named",
                g::object([
                    ("op", g::constant("ResetNamed")),
                    ("name", g::element(["pa", "pb"])),
                    ("width", g::element([320i64, 640i64])),
                    ("key", g::option(g::element(["k1", "k2"]))),
                ]),
            )
            .weight(5),
            Choice::generated(
                "reset_anon",
                g::object([
                    ("op", g::constant("ResetAnon")),
                    ("width", g::element([96i64, 128i64])),
                    ("key", g::constant("a1")),
                ]),
            )
            .weight(10),
            Choice::generated(
                "inspect",
                g::object([
                    ("op", g::constant("Inspect")),
                    ("name", g::element(["pa", "pb", "s1", "s2", "ghost"])),
                ]),
            )
            .weight(5),
            Choice::generated(
                "shutdown",
                g::object([
                    ("op", g::constant("Shutdown")),
                    ("name", g::element(["pa", "pb"])),
                ]),
            )
            .weight(4),
            Choice::exact(Op::List).weight(4),
        ]
    }

    fn act(&self, app: &mut App, action: Op, ctx: &mut Ctx<Model>) -> Result<Value, Failure> {
        match action {
            Op::ResetNamed { name, width, key } => {
                let existing = key.as_ref().and_then(|k| ctx.state.keys.get(k)).cloned();
                let send_key = if ctx.bug(BUG) { None } else { key.clone() };
                let mut args = json!({"session": name.clone(), "width": width});
                if let Some(k) = &send_key {
                    args["request_key"] = json!(k);
                }
                let res = app.call("session_reset", args)?;
                if let Some(existing) = existing {
                    let same_args = existing.kind == "named"
                        && existing.name.as_deref() == Some(name.as_str())
                        && existing.width == width;
                    if existing.closed {
                        let expected = if same_args {
                            "NOT_FOUND"
                        } else {
                            "INVALID_STATE"
                        };
                        let err = err_value(&res, "M-BB-21-1@closed-key")?;
                        expect_code(&err, expected, "M-BB-21-1@closed-key")?;
                        return Ok(json!({"op": "ResetNamed", "result": "closed"}));
                    }
                    if !same_args {
                        let err = err_value(&res, "M-BB-21-1@key-clash")?;
                        expect_code(&err, "INVALID_STATE", "M-BB-21-1@key-clash")?;
                        return Ok(json!({"op": "ResetNamed", "result": "clash"}));
                    }
                    let v = ok_value(&res, "M-BB-21-1@key-replay")?;
                    if v["session"].as_str() != Some(name.as_str())
                        || v["resolution"][0].as_i64() != Some(width)
                    {
                        return Err(Failure::mismatch(
                            "M-BB-21-1@key-replay",
                            json!({"session": name, "width": width}),
                            v,
                        ));
                    }
                    return Ok(json!({"op": "ResetNamed", "result": "replay", "session": name}));
                }
                let v = ok_value(&res, "M-BB-21-1@reset-named")?;
                if v["session"].as_str() != Some(name.as_str())
                    || v["object_count"].as_i64() != Some(0)
                    || v["resolution"][0].as_i64() != Some(width)
                {
                    return Err(Failure::mismatch(
                        "M-BB-21-1@reset-named",
                        json!({"session": name, "width": width, "object_count": 0}),
                        v,
                    ));
                }
                let pid = read_live_pid(&app.sb, &name).ok_or_else(|| {
                    Failure::assert(
                        "M-BB-21-1@worker-missing",
                        format!("no live worker lock for '{name}' after reset"),
                    )
                })?;
                if let Some(prev) = ctx.state.sessions.get(&name)
                    && let Some(old_pid) = prev.pid
                    && old_pid != pid
                {
                    return Err(Failure::mismatch("M-BB-21-1@worker-reuse", old_pid, pid));
                }
                ctx.state.sessions.insert(
                    name.clone(),
                    SessionModel {
                        pending: false,
                        pid: Some(pid),
                    },
                );
                if let Some(k) = key {
                    ctx.state.keys.insert(
                        k,
                        KeyModel {
                            kind: "named".into(),
                            name: Some(name.clone()),
                            width,
                            session: name.clone(),
                            closed: false,
                        },
                    );
                }
                Ok(json!({"op": "ResetNamed", "result": "ok", "session": name, "pid": pid}))
            }
            Op::ResetAnon { width, key } => {
                let existing = ctx.state.keys.get(&key).cloned();
                let send_key = if ctx.bug(BUG) {
                    None
                } else {
                    Some(key.clone())
                };
                let mut args = json!({"width": width});
                if let Some(k) = &send_key {
                    args["request_key"] = json!(k);
                }
                let res = app.call("session_reset", args)?;
                if let Some(existing) = existing {
                    let same_args = existing.kind == "anon" && existing.width == width;
                    if !same_args {
                        let err = err_value(&res, "M-BB-21-1@key-clash")?;
                        expect_code(&err, "INVALID_STATE", "M-BB-21-1@key-clash")?;
                        return Ok(json!({"op": "ResetAnon", "result": "clash"}));
                    }
                    let v = ok_value(&res, "M-BB-21-1@key-replay")?;
                    if v["session"].as_str() != Some(existing.session.as_str())
                        || v["state"].as_str() != Some("pending")
                    {
                        return Err(Failure::mismatch(
                            "M-BB-21-1@key-replay",
                            json!({"session": existing.session, "state": "pending"}),
                            v,
                        ));
                    }
                    return Ok(json!({
                        "op": "ResetAnon",
                        "result": "replay",
                        "session": existing.session
                    }));
                }
                let v = ok_value(&res, "M-BB-21-1@pending-reset")?;
                let Some(session) = v["session"].as_str().map(str::to_owned) else {
                    return Err(Failure::assert(
                        "M-BB-21-1@pending-reset",
                        format!("missing session: {v}"),
                    ));
                };
                if v["state"].as_str() != Some("pending") || v["expires_at"].as_u64().is_none() {
                    return Err(Failure::mismatch(
                        "M-BB-21-1@pending-reset",
                        json!({"state": "pending", "expires_at": "u64"}),
                        v,
                    ));
                }
                let next_seq = ctx.state.anon_seq + 1;
                let expected = format!("s{next_seq}");
                if session != expected {
                    return Err(Failure::mismatch(
                        "M-BB-21-1@pending-reset",
                        expected,
                        session.clone(),
                    ));
                }
                if session_record_path(&app.sb.runtime_dir, &session).exists()
                    || life_lock_path(&app.sb.runtime_dir, &session).exists()
                {
                    return Err(Failure::assert(
                        "M-BB-21-1@pending-no-worker",
                        format!("pending reset '{session}' created a record or lock"),
                    ));
                }
                ctx.state.anon_seq += 1;
                ctx.state.sessions.insert(
                    session.clone(),
                    SessionModel {
                        pending: true,
                        pid: None,
                    },
                );
                ctx.state.keys.insert(
                    key,
                    KeyModel {
                        kind: "anon".into(),
                        name: None,
                        width,
                        session: session.clone(),
                        closed: false,
                    },
                );
                Ok(json!({"op": "ResetAnon", "result": "pending", "session": session}))
            }
            Op::Inspect { name } => {
                let res = app.call("scene_inspect", json!({"session": name}))?;
                let model_session = ctx.state.sessions.get(&name).cloned();
                match model_session {
                    None => {
                        let err = err_value(&res, "M-BB-21-1@unknown-session")?;
                        expect_code(&err, "NOT_FOUND", "M-BB-21-1@unknown-session")?;
                        if session_record_path(&app.sb.runtime_dir, &name).exists() {
                            return Err(Failure::assert(
                                "M-BB-21-1@unknown-session",
                                format!("inspect of absent session '{name}' created a record"),
                            ));
                        }
                        Ok(json!({"op": "Inspect", "result": "not_found"}))
                    }
                    Some(session) => {
                        let v = ok_value(&res, "M-BB-21-1@inspect")?;
                        if v["objects_total"].as_u64() != Some(0) || v["engine"].as_str().is_none()
                        {
                            return Err(Failure::mismatch(
                                "M-BB-21-1@inspect",
                                json!({"objects_total": 0, "engine": "string"}),
                                v,
                            ));
                        }
                        let pid = read_live_pid(&app.sb, &name).ok_or_else(|| {
                            Failure::assert(
                                "M-BB-21-1@materialize",
                                format!("session '{name}' has no live lock after inspect"),
                            )
                        })?;
                        if let Some(old) = session.pid
                            && old != pid
                        {
                            return Err(Failure::mismatch("M-BB-21-1@worker-reuse", old, pid));
                        }
                        ctx.state.sessions.insert(
                            name.clone(),
                            SessionModel {
                                pending: false,
                                pid: Some(pid),
                            },
                        );
                        Ok(json!({
                            "op": "Inspect",
                            "result": "ok",
                            "session": name,
                            "pid": pid,
                            "was_pending": session.pending
                        }))
                    }
                }
            }
            Op::Shutdown { name } => {
                let existed = ctx.state.sessions.contains_key(&name);
                let res = app.call("session_shutdown", json!({"session": name}))?;
                if !existed {
                    let err = err_value(&res, "M-BB-21-1@shutdown-absent")?;
                    expect_code(&err, "NOT_FOUND", "M-BB-21-1@shutdown-absent")?;
                    return Ok(json!({"op": "Shutdown", "result": "not_found"}));
                }
                let v = ok_value(&res, "M-BB-21-1@shutdown")?;
                if v["bye"] != json!(true) || v["session_id"].as_str() != Some(name.as_str()) {
                    return Err(Failure::mismatch(
                        "M-BB-21-1@shutdown",
                        json!({"bye": true, "session_id": name}),
                        v,
                    ));
                }
                wait_session_gone(&app.sb, &name, "M-BB-21-1@shutdown-leak")?;
                ctx.state.sessions.remove(&name);
                for key_model in ctx.state.keys.values_mut() {
                    if key_model.session == name {
                        key_model.closed = true;
                    }
                }
                Ok(json!({"op": "Shutdown", "result": "ok", "session": name}))
            }
            Op::List => {
                let res = app.call("session_list", json!({}))?;
                let v = ok_value(&res, "M-BB-21-1@list")?;
                let listed: Vec<String> = v["sessions"]
                    .as_array()
                    .map(|items| {
                        items
                            .iter()
                            .filter_map(Value::as_str)
                            .map(str::to_owned)
                            .collect()
                    })
                    .unwrap_or_default();
                let expected: Vec<String> = ctx.state.sessions.keys().cloned().collect();
                if listed != expected {
                    return Err(Failure::mismatch(
                        "M-BB-21-1@session-list",
                        expected,
                        listed,
                    ));
                }
                let entries = v["entries"].as_array().cloned().unwrap_or_default();
                for (name, session) in &ctx.state.sessions {
                    let Some(entry) = entries
                        .iter()
                        .find(|e| e["session"].as_str() == Some(name.as_str()))
                    else {
                        return Err(Failure::assert(
                            "M-BB-21-1@session-list",
                            format!("missing entry for {name}: {v}"),
                        ));
                    };
                    let expected_state = if session.pending {
                        "pending"
                    } else {
                        "running"
                    };
                    if entry["state"].as_str() != Some(expected_state) {
                        return Err(Failure::mismatch(
                            "M-BB-21-1@session-list",
                            expected_state,
                            entry["state"].clone(),
                        ));
                    }
                }
                Ok(json!({"op": "List", "result": "ok", "sessions": expected}))
            }
        }
    }

    fn check(&self, app: &App, ctx: &Ctx<Model>) -> Result<(), Failure> {
        let root = &app.sb.runtime_dir;
        let mut expected_running = 0usize;
        for (name, session) in &ctx.state.sessions {
            let record = session_record_path(root, name);
            let lock = life_lock_path(root, name);
            if session.pending {
                if record.exists() || lock.exists() {
                    return Err(Failure::assert(
                        "M-BB-21-1@pending-no-worker",
                        format!("pending session '{name}' has a record or lock"),
                    ));
                }
            } else {
                expected_running += 1;
                if !record.exists() {
                    return Err(Failure::assert(
                        "M-BB-21-1@worker-missing",
                        format!("running session '{name}' has no record"),
                    ));
                }
                let live = lock_holder_pid(&lock);
                if live.is_none() {
                    return Err(Failure::assert(
                        "M-BB-21-1@worker-missing",
                        format!("running session '{name}' has no lock holder"),
                    ));
                }
                if let Some(expected_pid) = session.pid
                    && live != Some(expected_pid)
                {
                    return Err(Failure::mismatch(
                        "M-BB-21-1@worker-reuse",
                        expected_pid,
                        live,
                    ));
                }
            }
        }
        let mut records = 0usize;
        let mut held = 0usize;
        if let Ok(entries) = fs::read_dir(root.join("sessions")) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    continue;
                }
                let Some(file_name) = path.file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                if let Some(stem) = file_name.strip_suffix(".json") {
                    records += 1;
                    let expected = ctx
                        .state
                        .sessions
                        .get(stem)
                        .is_some_and(|session| !session.pending);
                    if !expected {
                        return Err(Failure::assert(
                            "M-BB-21-1@no-duplicate-workers",
                            format!(
                                "unexpected session record {file_name} (model {:?})",
                                ctx.state.sessions
                            ),
                        ));
                    }
                } else if let Some(stem) = file_name.strip_suffix(".lock") {
                    if is_flock_held(&path) {
                        held += 1;
                        let expected = ctx
                            .state
                            .sessions
                            .get(stem)
                            .is_some_and(|session| !session.pending);
                        if !expected {
                            return Err(Failure::assert(
                                "M-BB-21-1@no-duplicate-workers",
                                format!(
                                    "unexpected worker lock {file_name} (model {:?})",
                                    ctx.state.sessions
                                ),
                            ));
                        }
                    } else {
                        return Err(Failure::assert(
                            "M-BB-21-1@no-duplicate-workers",
                            format!("stale unheld lock file {file_name}"),
                        ));
                    }
                }
            }
        }
        if records != expected_running || held != expected_running {
            return Err(Failure::assert(
                "M-BB-21-1@no-duplicate-workers",
                format!(
                    "records={records} held={held} expected_running={expected_running} model={:?}",
                    ctx.state.sessions
                ),
            ));
        }
        Ok(())
    }

    fn finish(&self, app: &mut App, ctx: &mut Ctx<Model>) -> Result<(), Failure> {
        let names: Vec<String> = ctx.state.sessions.keys().cloned().collect();
        for name in names {
            let res = app.call("session_shutdown", json!({"session": name}))?;
            let v = ok_value(&res, "M-BB-21-1@finish-shutdown")?;
            if v["bye"] != json!(true) {
                return Err(Failure::assert(
                    "M-BB-21-1@finish-shutdown",
                    format!("shutdown {name}: {v}"),
                ));
            }
            wait_session_gone(&app.sb, &name, "M-BB-21-1@leaks")?;
        }
        let rt = app.sb.runtime_dir.clone();
        let clean = ba_tear_bb::wait_until(
            Duration::from_secs(10),
            Duration::from_millis(50),
            "all session files gone",
            || {
                let sessions_clean = match fs::read_dir(rt.join("sessions")) {
                    Ok(entries) => entries.flatten().all(|entry| {
                        let path = entry.path();
                        if path.is_dir() {
                            return true;
                        }
                        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                            return true;
                        };
                        !(name.ends_with(".json") || name.ends_with(".lock"))
                    }),
                    Err(_) => true,
                };
                let sockets_clean = match fs::read_dir(rt.join("sockets")) {
                    Ok(entries) => entries.flatten().all(|entry| entry.path().is_dir()),
                    Err(_) => true,
                };
                sessions_clean && sockets_clean
            },
        );
        if clean.is_err() {
            return Err(Failure::assert(
                "M-BB-21-1@leaks",
                "session records, locks or sockets remain after finish",
            ));
        }
        if let Some(mcp) = app.mcp.take() {
            let code = mcp
                .close(Duration::from_secs(15))
                .map_err(|e| Failure::assert("M-BB-21-1@finish", format!("close mcp: {e}")))?;
            if code != Some(0) {
                return Err(Failure::mismatch("M-BB-21-1@finish", Some(0), code));
            }
        }
        Ok(())
    }
}

pub fn tests() -> Vec<Box<dyn ErasedTest>> {
    if gpu_enabled() {
        return Vec::new();
    }
    vec![test(McpPooledModel)]
}
