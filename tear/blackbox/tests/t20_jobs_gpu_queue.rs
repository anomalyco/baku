//! T20: background jobs, job queue control plane, cancellation, streaming waits,
//! GPU slot arbitration and offline/status behaviour — black-box, zero internal crates.
#![cfg(unix)]

use ba_tear_bb::locks::{
    acquire_gpu_slot, flock_exclusive, is_flock_held, life_lock_path,
};
use ba_tear_bb::sync::{wait_path_gone, wait_until_some};
use ba_tear_bb::wire::{Client, ErrorCode, read_frame, write_frame};
use ba_tear_bb::{Daemon, DaemonOpts, Sandbox, bb_property, require_blood};
use serde_json::{Value, json};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, ExitStatus, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tear_pbt::prelude::*;

struct Rig {
    daemon: Daemon,
    sb: Sandbox,
}

impl Rig {
    fn direct(label: &str, session: &str, max_jobs: Option<usize>, env: &[(&str, &str)]) -> Self {
        let sb = Sandbox::new(label).expect("sandbox");
        let mut opts = DaemonOpts::direct(session);
        if let Some(n) = max_jobs {
            opts = opts.max_jobs(n);
        }
        for (k, v) in env {
            opts = opts.env(*k, *v);
        }
        let daemon = Daemon::start_in(&sb, opts).expect("start direct daemon");
        Self { daemon, sb }
    }

    fn supervised(label: &str, session: &str) -> Self {
        let sb = Sandbox::new(label).expect("sandbox");
        let daemon = Daemon::start_in(&sb, DaemonOpts::supervised(session))
            .expect("start supervised daemon");
        Self { daemon, sb }
    }

    fn client(&self) -> Client {
        self.daemon.client().expect("connect daemon client")
    }

    fn finish(&mut self) {
        self.daemon.finish().expect("M-ALL-3 clean stop");
    }
}

fn submit_bg(client: &mut Client, prop: &str, cmd: &str, mut params: Value) -> Value {
    let obj = params.as_object_mut().expect("params object");
    obj.insert("background".to_string(), json!(true));
    client
        .call(cmd, params)
        .unwrap_or_else(|e| panic!("{prop}: {cmd} call: {e}"))
        .expect_ok(prop)
        .unwrap_or_else(|e| panic!("{prop}: {cmd} submit: {e}"))
}

fn job_status(client: &mut Client, prop: &str, id: &str) -> Value {
    client
        .call("job.status", json!({ "job_id": id }))
        .unwrap_or_else(|e| panic!("{prop}: job.status {id}: {e}"))
        .expect_ok(prop)
        .unwrap_or_else(|e| panic!("{prop}: job.status {id}: {e}"))
}

fn list_jobs(client: &mut Client, prop: &str, params: Value) -> Value {
    client
        .call("job.list", params)
        .unwrap_or_else(|e| panic!("{prop}: job.list: {e}"))
        .expect_ok(prop)
        .unwrap_or_else(|e| panic!("{prop}: job.list: {e}"))
}

fn wait_job_with(client: &mut Client, prop: &str, id: &str, extra: Value) -> Value {
    let mut params = json!({ "job_id": id });
    if let (Some(dst), Some(src)) = (params.as_object_mut(), extra.as_object()) {
        for (k, v) in src {
            dst.insert(k.clone(), v.clone());
        }
    }
    client
        .call("job.wait", params)
        .unwrap_or_else(|e| panic!("{prop}: job.wait {id}: {e}"))
        .expect_ok(prop)
        .unwrap_or_else(|e| panic!("{prop}: job.wait {id}: {e}"))
}

fn wait_job(client: &mut Client, prop: &str, id: &str) -> Value {
    wait_job_with(client, prop, id, json!({}))
}

fn wait_job_state(
    client: &mut Client,
    prop: &str,
    id: &str,
    wanted: &[&str],
    timeout: Duration,
) -> Value {
    wait_until_some(
        timeout,
        Duration::from_millis(5),
        &format!("{prop}: job {id} reaches {wanted:?}"),
        || {
            let reply = client.call("job.status", json!({ "job_id": id })).ok()?;
            let st = reply.expect_ok(prop).ok()?;
            let state = st["state"].as_str()?;
            wanted.contains(&state).then_some(st)
        },
    )
    .unwrap_or_else(|e| panic!("{e:#}"))
}

fn parse_job_id(id: &str) -> Option<(&str, u64)> {
    let rest = id.strip_prefix("job-")?;
    let (incarnation, seq) = rest.split_once('-')?;
    if incarnation.len() != 16
        || !incarnation
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return None;
    }
    if seq.len() != 6 || !seq.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((incarnation, seq.parse().ok()?))
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

struct RawWait {
    response: Value,
    events: Vec<Value>,
    keepalives: usize,
    first_keepalive_ms: Option<u128>,
    elapsed_ms: u128,
}

fn raw_wait_at(socket: &Path, token: Option<String>, params: Value, timeout: Duration) -> RawWait {
    let mut client = Client::connect(socket, token.clone()).expect("raw connect");
    client.set_timeout(timeout);
    let req = json!({
        "id": "raw1",
        "cmd": "job.wait",
        "params": params,
        "token": token,
        "protocol": 6,
    });
    let start = Instant::now();
    write_frame(client.stream_mut(), &req).expect("raw write");
    let mut out = RawWait {
        response: Value::Null,
        events: Vec::new(),
        keepalives: 0,
        first_keepalive_ms: None,
        elapsed_ms: 0,
    };
    loop {
        let frame = read_frame(client.stream_mut())
            .expect("raw read")
            .expect("daemon closed raw socket");
        if frame.get("ok").is_some() {
            out.response = frame;
            break;
        }
        if frame.get("keepalive") == Some(&json!(true)) {
            out.keepalives += 1;
            if out.first_keepalive_ms.is_none() {
                out.first_keepalive_ms = Some(start.elapsed().as_millis());
            }
            continue;
        }
        out.events.push(frame);
    }
    out.elapsed_ms = start.elapsed().as_millis();
    out
}

fn read_text(path: &Path) -> String {
    fs::read_to_string(path).unwrap_or_default()
}

struct Spawned {
    child: Child,
    stdout: PathBuf,
    stderr: PathBuf,
}

fn spawn_ba(
    sb: &Sandbox,
    args: &[&str],
    env: &[(&str, &str)],
    dir: &Path,
    tag: &str,
) -> Spawned {
    fs::create_dir_all(dir).expect("spawn dir");
    let stdout = dir.join(format!("{tag}.out"));
    let stderr = dir.join(format!("{tag}.err"));
    let out_f = File::create(&stdout).expect("stdout file");
    let err_f = File::create(&stderr).expect("stderr file");
    let mut cmd = sb.ba_cmd();
    cmd.args(args);
    for (k, v) in env {
        cmd.env(k, v);
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::from(out_f))
        .stderr(Stdio::from(err_f));
    let child = cmd.spawn().expect("spawn ba");
    Spawned {
        child,
        stdout,
        stderr,
    }
}

fn wait_child(child: &mut Child, secs: u64, desc: &str) -> ExitStatus {
    wait_until_some(
        Duration::from_secs(secs),
        Duration::from_millis(20),
        desc,
        || child.try_wait().expect("try_wait"),
    )
    .unwrap_or_else(|e| panic!("{desc}: {e:#}"))
}

fn wait_file_contains(path: &Path, needle: &str, secs: u64, desc: &str) -> String {
    wait_until_some(
        Duration::from_secs(secs),
        Duration::from_millis(20),
        desc,
        || {
            let text = read_text(path);
            text.contains(needle).then_some(text)
        },
    )
    .unwrap_or_else(|e| panic!("{desc}: {e:#}; file={}", read_text(path)))
}

fn stderr_json_lines(text: &str) -> Vec<Value> {
    text.lines()
        .filter_map(|line| serde_json::from_str::<Value>(line.trim()).ok())
        .filter(Value::is_object)
        .collect()
}

fn parse_held_seconds(line: &str) -> Option<u64> {
    let rest = line.strip_prefix("slot 1: worker-sess (held ")?;
    let secs = rest.strip_suffix(" s)")?;
    secs.parse().ok()
}

fn hold_ticket(
    queue_dir: &Path,
    priority: i32,
    seq: u64,
    session: &str,
    pid: u32,
    since: u64,
) -> (File, String) {
    fs::create_dir_all(queue_dir).expect("queue dir");
    let rank = 100 - priority.clamp(-100, 100);
    let name = format!("{rank:03}-{seq:020}.ticket");
    let tmp = queue_dir.join(format!(".new-{pid}-{seq}"));
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(&tmp)
        .expect("ticket file");
    flock_exclusive(&file).expect("lock ticket");
    let record = json!({ "session": session, "pid": pid, "since": since });
    let mut writer = &file;
    writer
        .write_all(record.to_string().as_bytes())
        .expect("write ticket holder");
    fs::rename(&tmp, queue_dir.join(&name)).expect("rename ticket");
    (file, name)
}

/// P-BB-20-1: Background submission contract, unique job ids, stripped job-control
/// keys, canonical unnamed name (cmd), and wait result for generated selftest jobs.
#[test]
fn p_bb_20_1_background_submit_property() {
    let mut rig = Rig::direct("t20-bg-prop", "s", None, &[]);
    let mut client = rig.client();
    bb_property(
        "P-BB-20-1",
        6,
        gens::tuple((
            gens::u32_range(1..=3),
            gens::u32_range(0..=8),
            gens::bool(),
            gens::alphanumeric().min_len(1).max_len(8),
        )),
        |_cx, (steps, step_ms, named, name)| {
            let mut params = json!({ "steps": steps, "step_ms": step_ms });
            if named {
                params["job_name"] = json!(name.clone());
            }
            let reply = submit_bg(&mut client, "P-BB-20-1", "daemon.selftest", params.clone());
            prop_assert_eq!(reply["accepted"].as_bool(), Some(true));
            prop_assert_eq!(reply["background"].as_bool(), Some(true));
            prop_assert_eq!(reply["cmd"].as_str(), Some("daemon.selftest"));
            prop_assert_eq!(reply["state"].as_str(), Some("queued"));
            prop_assert_eq!(reply["session"].as_str(), Some("s"));
            let job_id = reply["job_id"].as_str().expect("job_id string");
            prop_assert!(
                parse_job_id(job_id).is_some(),
                "P-BB-20-1: malformed job id {job_id}"
            );
            let detail = job_status(&mut client, "P-BB-20-1", job_id);
            let params_obj = detail["params"].as_object().expect("params object");
            prop_assert!(!params_obj.contains_key("background"));
            prop_assert!(!params_obj.contains_key("job_name"));
            prop_assert_eq!(detail["params"]["steps"].as_u64(), Some(u64::from(steps)));
            prop_assert_eq!(
                detail["params"]["step_ms"].as_u64(),
                Some(u64::from(step_ms))
            );
            let expected_name = if named { name.as_str() } else { "daemon.selftest" };
            prop_assert_eq!(
                detail["name"].as_str(),
                Some(expected_name),
                "P-BB-20-1: name mismatch for {job_id}"
            );
            let done = wait_job(&mut client, "P-BB-20-1", job_id);
            prop_assert_eq!(done["state"].as_str(), Some("succeeded"));
            prop_assert_eq!(done["timed_out"].as_bool(), Some(false));
            prop_assert_eq!(done["result"]["steps"].as_u64(), Some(u64::from(steps)));
            prop_assert_eq!(done["result"]["gpu"].as_bool(), Some(false));
            prop_assert!(done["error"].is_null());
        },
    )
    .check();
    rig.finish();
}

/// P-BB-20-1: background:true on real commands (render.frame, render.sequence,
/// program.run), synchronous background:false stripping, and validate-before-queue.
#[test]
fn p_bb_20_1_background_real_commands() {
    let _ = require_blood("P-BB-20-1");
    let mut rig = Rig::direct("t20-bg-real", "s", None, &[]);
    let mut client = rig.client();

    let script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let n = baku.arg_str("box", "BgBox")
    let m = s.material("Mat", baku.pbr(0.8, 0.1, 0.1, 0.0, 0.5))?
    let _ = s.box(n, 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.5)?.mat(m)?
    s.light(baku.point(500.0, 0.1).at(2.0, -2.0, 3.0))?
    s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(3.0, -3.0, 2.5).look_at(0.0, 0.0, 0.5) })?
}
"#;
    let script_path = rig.sb.write_file("bg_real.blood", script).expect("write blood");
    let script_s = script_path.to_string_lossy().into_owned();
    let sync_script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let n = baku.arg_str("box", "SyncBox")
    let m = s.material("SyncMat", baku.pbr(0.8, 0.1, 0.1, 0.0, 0.5))?
    let _ = s.box(n, 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.5)?.mat(m)?
    s.frame(0u32)?
}
"#;
    let sync_path = rig.sb.write_file("bg_sync.blood", sync_script).expect("write sync blood");
    let sync_s = sync_path.to_string_lossy().into_owned();

    // 1. program.run background with job_name and Blood edit.
    let edit = submit_bg(
        &mut client,
        "P-BB-20-1",
        "program.run",
        json!({
            "path": script_s,
            "args": ["box=BgBox"],
            "job_name": "blood-edit",
        }),
    );
    let edit_id = edit["job_id"].as_str().expect("edit job id").to_string();
    let edit_done = wait_job(&mut client, "P-BB-20-1", &edit_id);
    assert_eq!(
        edit_done["state"].as_str(),
        Some("succeeded"),
        "P-BB-20-1: program.run background failed: {edit_done}"
    );
    assert_eq!(edit_done["result"]["ok"].as_bool(), Some(true));
    assert_eq!(edit_done["name"].as_str(), Some("blood-edit"));
    let edit_params = edit_done["params"].as_object().expect("params");
    assert!(!edit_params.contains_key("background"));
    assert!(!edit_params.contains_key("job_name"));
    assert_eq!(edit_params.get("path").and_then(Value::as_str), Some(script_s.as_str()));
    let obj = client
        .call("scene.object_inspect", json!({ "name": "BgBox" }))
        .expect("object_inspect")
        .expect_ok("P-BB-20-1")
        .expect("object_inspect ok");
    assert_eq!(obj["name"].as_str(), Some("BgBox"), "P-BB-20-1: background edit not visible: {obj}");

    // 2. Synchronous background:false strips job_name and returns the command result,
    // creating no job record.
    let before = list_jobs(&mut client, "P-BB-20-1", json!({ "limit": 1000 }));
    let total_before = before["total"].as_u64().expect("total");
    let sync_run = client
        .call(
            "program.run",
            json!({
                "path": sync_s,
                "args": ["box=SyncBox"],
                "background": false,
                "job_name": "must-not-create-job",
            }),
        )
        .expect("sync program.run call")
        .expect_ok("P-BB-20-1")
        .expect("sync program.run ok");
    assert_eq!(sync_run["ok"].as_bool(), Some(true), "P-BB-20-1: sync run: {sync_run}");
    assert!(sync_run.get("job_id").is_none());
    let after_sync = list_jobs(&mut client, "P-BB-20-1", json!({ "limit": 1000 }));
    assert_eq!(
        after_sync["total"].as_u64(),
        Some(total_before),
        "P-BB-20-1: background:false created a job"
    );
    let obj2 = client
        .call("scene.object_inspect", json!({ "name": "SyncBox" }))
        .expect("object_inspect sync")
        .expect_ok("P-BB-20-1")
        .expect("object_inspect sync ok");
    assert_eq!(obj2["name"].as_str(), Some("SyncBox"));

    // 3. render.frame and render.sequence background submissions keep the contract and
    // reach a terminal state (GPU-free refuses preview engines cleanly).
    let out_png = rig.sb.path("frame.png").to_string_lossy().into_owned();
    let frame = submit_bg(
        &mut client,
        "P-BB-20-1",
        "render.frame",
        json!({ "preset": "workbench", "width": 32, "height": 18, "path": out_png }),
    );
    let frame_id = frame["job_id"].as_str().expect("frame id").to_string();
    assert_eq!(frame["cmd"].as_str(), Some("render.frame"));
    let frame_done = wait_job(&mut client, "P-BB-20-1", &frame_id);
    assert_eq!(frame_done["name"].as_str(), Some("render.frame"));
    let frame_params = frame_done["params"].as_object().expect("frame params");
    assert!(!frame_params.contains_key("background"));
    assert_eq!(frame_params.get("width").and_then(Value::as_u64), Some(32));
    assert_terminal_outcome(&frame_done, "P-BB-20-1");

    let seq_dir = rig.sb.path("seq").to_string_lossy().into_owned();
    let seq = submit_bg(
        &mut client,
        "P-BB-20-1",
        "render.sequence",
        json!({
            "out_dir": seq_dir,
            "frames": [1],
            "width": 32,
            "height": 18,
            "engine": "BLENDER_WORKBENCH",
            "device": "CPU",
            "job_name": "seq-1",
        }),
    );
    let seq_id = seq["job_id"].as_str().expect("seq id").to_string();
    assert_eq!(seq["cmd"].as_str(), Some("render.sequence"));
    let seq_done = wait_job(&mut client, "P-BB-20-1", &seq_id);
    let seq_params = seq_done["params"].as_object().expect("seq params");
    assert!(!seq_params.contains_key("background"));
    assert!(!seq_params.contains_key("job_name"));
    assert_eq!(seq_params.get("frames"), Some(&json!([1])));
    assert_terminal_outcome(&seq_done, "P-BB-20-1");

    // 4. Validate-before-queue: invalid render.frame params are rejected immediately
    // and nothing is enqueued; job.* rejects job options.
    let before_invalid = list_jobs(&mut client, "P-BB-20-1", json!({ "limit": 1000 }));
    let total_invalid = before_invalid["total"].as_u64().expect("total");
    let _err = client
        .err(
            "P-BB-20-1",
            "render.frame",
            json!({ "preset": "workbench", "width": 1, "background": true }),
            ErrorCode::ValidationError,
        )
        .expect("invalid background render.frame must be rejected");
    let after_invalid = list_jobs(&mut client, "P-BB-20-1", json!({ "limit": 1000 }));
    assert_eq!(
        after_invalid["total"].as_u64(),
        Some(total_invalid),
        "P-BB-20-1: rejected background submission was enqueued"
    );
    let _err2 = client
        .err(
            "P-BB-20-1",
            "job.list",
            json!({ "background": true }),
            ErrorCode::ValidationError,
        )
        .expect("job.list must reject background option");

    rig.finish();
}

fn assert_terminal_outcome(record: &Value, prop: &str) {
    let state = record["state"].as_str().expect("state");
    assert!(
        matches!(state, "succeeded" | "failed"),
        "{prop}: unexpected terminal state {state}: {record}"
    );
    assert_eq!(record["timed_out"].as_bool(), Some(false));
    assert!(
        record["finished_at"].as_f64().is_some(),
        "{prop}: terminal job missing finished_at: {record}"
    );
    if state == "succeeded" {
        assert_eq!(record["progress"].as_f64(), Some(1.0));
        assert!(record["result"].is_object(), "{prop}: succeeded result missing: {record}");
        assert!(record["error"].is_null());
    } else {
        assert!(record["progress"].as_f64().is_some_and(|p| p <= 0.99));
        assert!(record["result"].is_null());
        let err = &record["error"];
        assert!(err["code"].as_str().is_some_and(|s| !s.is_empty()));
        assert!(err["message"].as_str().is_some_and(|s| !s.is_empty()));
    }
}

/// P-BB-20-2: FIFO queue positions, newest-first job.list, state/list/cmd filters,
/// limit/matched/total accounting and terminal queue_position clearing.
#[test]
fn p_bb_20_2_fifo_queue_positions_and_list_filters() {
    let mut rig = Rig::direct("t20-fifo", "s", None, &[]);
    let mut client = rig.client();
    let mut iteration = 0u32;
    bb_property(
        "P-BB-20-2",
        6,
        gens::tuple((
            gens::u32_range(0..=3),
            gens::u32_range(1..=5),
            gens::i32_range(0..=4),
        )),
        |_cx, (n_extra, limit, filter_kind)| {
            let prefix = format!("iso{iteration}");
            iteration += 1;
            let blocker = submit_bg(
                &mut client,
                "P-BB-20-2",
                "daemon.selftest",
                json!({ "steps": 40, "step_ms": 30, "job_name": format!("{prefix}-blocker") }),
            );
            let blocker_id = blocker["job_id"].as_str().expect("blocker id").to_string();
            let _ = wait_job_state(
                &mut client,
                "P-BB-20-2",
                &blocker_id,
                &["running"],
                Duration::from_secs(5),
            );

            let mut batch = vec![blocker_id.clone()];
            let mut extras = Vec::new();
            for i in 0..n_extra {
                let reply = submit_bg(
                    &mut client,
                    "P-BB-20-2",
                    "daemon.selftest",
                    json!({
                        "steps": 1,
                        "step_ms": 0,
                        "job_name": format!("{prefix}-{i}"),
                    }),
                );
                prop_assert_eq!(reply["state"].as_str(), Some("queued"));
                let id = reply["job_id"].as_str().expect("extra id").to_string();
                batch.push(id.clone());
                extras.push(id);
            }
            for (i, id) in extras.iter().enumerate() {
                let st = job_status(&mut client, "P-BB-20-2", id);
                prop_assert_eq!(st["state"].as_str(), Some("queued"));
                prop_assert_eq!(st["queue_position"].as_u64(), Some(i as u64));
            }
            let blocker_st = job_status(&mut client, "P-BB-20-2", &blocker_id);
            prop_assert_eq!(blocker_st["state"].as_str(), Some("running"));
            prop_assert!(blocker_st["queue_position"].is_null());

            let all = list_jobs(
                &mut client,
                "P-BB-20-2",
                json!({ "cmd": "daemon.selftest", "limit": 1000 }),
            );
            let all_jobs = all["jobs"].as_array().expect("jobs array");
            let got_batch: Vec<String> = all_jobs
                .iter()
                .filter_map(|j| j["job_id"].as_str())
                .filter(|id| batch.iter().any(|b| b == id))
                .map(str::to_string)
                .collect();
            let expected_batch: Vec<String> = batch.iter().rev().cloned().collect();
            prop_assert_eq!(got_batch, expected_batch);
            prop_assert_eq!(all["count"].as_u64(), Some(all_jobs.len() as u64));
            prop_assert_eq!(all["matched"].as_u64(), Some(all_jobs.len() as u64));
            prop_assert!(all["total"].as_u64().is_some_and(|t| t >= all_jobs.len() as u64));

            match filter_kind {
                0 => {
                    let queued = list_jobs(
                        &mut client,
                        "P-BB-20-2",
                        json!({ "cmd": "daemon.selftest", "state": "queued", "limit": 1000 }),
                    );
                    let ids: Vec<String> = queued["jobs"]
                        .as_array()
                        .expect("queued array")
                        .iter()
                        .filter_map(|j| j["job_id"].as_str())
                        .filter(|id| batch.iter().any(|b| b == id))
                        .map(str::to_string)
                        .collect();
                    let expected_extras: Vec<String> = extras.iter().rev().cloned().collect();
                    prop_assert_eq!(ids, expected_extras);
                    for job in queued["jobs"].as_array().expect("queued jobs") {
                        prop_assert_eq!(job["state"].as_str(), Some("queued"));
                    }
                }
                1 => {
                    let active = list_jobs(
                        &mut client,
                        "P-BB-20-2",
                        json!({
                            "cmd": "daemon.selftest",
                            "state": ["queued", "running"],
                            "limit": 1000,
                        }),
                    );
                    for job in active["jobs"].as_array().expect("active jobs") {
                        let state = job["state"].as_str().unwrap_or("");
                        prop_assert!(matches!(state, "queued" | "running"));
                    }
                    let active_ids: Vec<String> = active["jobs"]
                        .as_array()
                        .expect("active array")
                        .iter()
                        .filter_map(|j| j["job_id"].as_str())
                        .filter(|id| batch.iter().any(|b| b == id))
                        .map(str::to_string)
                        .collect();
                    prop_assert_eq!(active_ids, expected_batch);
                }
                2 => {
                    let other_cmd = list_jobs(
                        &mut client,
                        "P-BB-20-2",
                        json!({ "cmd": "render.frame", "limit": 1000 }),
                    );
                    let other_ids: Vec<String> = other_cmd["jobs"]
                        .as_array()
                        .expect("other array")
                        .iter()
                        .filter_map(|j| j["job_id"].as_str())
                        .filter(|id| batch.iter().any(|b| b == id))
                        .map(str::to_string)
                        .collect();
                    prop_assert!(other_ids.is_empty());
                    prop_assert!(other_cmd["matched"].as_u64().is_some());
                }
                3 => {
                    let full = list_jobs(
                        &mut client,
                        "P-BB-20-2",
                        json!({ "cmd": "daemon.selftest", "limit": 1000 }),
                    );
                    let limited = list_jobs(
                        &mut client,
                        "P-BB-20-2",
                        json!({ "cmd": "daemon.selftest", "limit": limit }),
                    );
                    let lim_jobs = limited["jobs"].as_array().expect("limited jobs");
                    prop_assert!(lim_jobs.len() <= limit as usize);
                    prop_assert_eq!(limited["count"].as_u64(), Some(lim_jobs.len() as u64));
                    prop_assert!(limited["matched"].as_u64().is_some_and(|m| m >= lim_jobs.len() as u64));
                    prop_assert_eq!(limited["total"], full["total"]);
                    let full_ids: Vec<&str> = full["jobs"]
                        .as_array()
                        .expect("full jobs")
                        .iter()
                        .filter_map(|j| j["job_id"].as_str())
                        .take(lim_jobs.len())
                        .collect();
                    let lim_ids: Vec<&str> = lim_jobs
                        .iter()
                        .filter_map(|j| j["job_id"].as_str())
                        .collect();
                    prop_assert_eq!(lim_ids, full_ids);
                }
                _ => {
                    let succeeded = list_jobs(
                        &mut client,
                        "P-BB-20-2",
                        json!({ "cmd": "daemon.selftest", "state": "succeeded", "limit": 1000 }),
                    );
                    let unfiltered = list_jobs(
                        &mut client,
                        "P-BB-20-2",
                        json!({ "cmd": "daemon.selftest", "limit": 1000 }),
                    );
                    let ids: Vec<String> = succeeded["jobs"]
                        .as_array()
                        .expect("succeeded jobs")
                        .iter()
                        .filter_map(|j| j["job_id"].as_str())
                        .map(str::to_string)
                        .collect();
                    let expected_ids: Vec<String> = unfiltered["jobs"]
                        .as_array()
                        .expect("unfiltered jobs")
                        .iter()
                        .filter(|j| j["state"].as_str() == Some("succeeded"))
                        .filter_map(|j| j["job_id"].as_str())
                        .map(str::to_string)
                        .collect();
                    prop_assert_eq!(ids, expected_ids);
                    for job in succeeded["jobs"].as_array().expect("succeeded jobs") {
                        prop_assert_eq!(job["state"].as_str(), Some("succeeded"));
                    }
                }
            }

            // Cancel queued extras, drain blocker, then verify string and array filters agree.
            for id in &extras {
                let reply = client
                    .call("job.cancel", json!({ "job_id": id }))
                    .expect("cancel call")
                    .expect_ok("P-BB-20-2")
                    .expect("cancel ok");
                prop_assert_eq!(reply["cancelled"].as_bool(), Some(true));
                prop_assert_eq!(reply["state"].as_str(), Some("cancelled"));
            }
            let _ = client
                .call("job.cancel", json!({ "job_id": &blocker_id }))
                .expect("cancel blocker");
            let blocker_done = wait_job(&mut client, "P-BB-20-2", &blocker_id);
            let blocker_state = blocker_done["state"].as_str().unwrap_or("");
            prop_assert!(matches!(blocker_state, "succeeded" | "cancelled"));
            for id in &extras {
                let st = job_status(&mut client, "P-BB-20-2", id);
                prop_assert_eq!(st["state"].as_str(), Some("cancelled"));
                prop_assert!(st["queue_position"].is_null());
            }
            if filter_kind == 2 {
                let succeeded = list_jobs(
                    &mut client,
                    "P-BB-20-2",
                    json!({ "cmd": "daemon.selftest", "state": "succeeded", "limit": 1000 }),
                );
                let as_list = list_jobs(
                    &mut client,
                    "P-BB-20-2",
                    json!({ "cmd": "daemon.selftest", "state": ["succeeded"], "limit": 1000 }),
                );
                let succeeded_ids: Vec<&str> = succeeded["jobs"]
                    .as_array()
                    .expect("succeeded jobs")
                    .iter()
                    .filter_map(|j| j["job_id"].as_str())
                    .collect();
                let list_ids: Vec<&str> = as_list["jobs"]
                    .as_array()
                    .expect("array-filter jobs")
                    .iter()
                    .filter_map(|j| j["job_id"].as_str())
                    .collect();
                prop_assert_eq!(succeeded_ids, list_ids);
                for job in as_list["jobs"].as_array().expect("array-filter jobs") {
                    prop_assert_eq!(job["state"].as_str(), Some("succeeded"));
                }
            }
        },
    )
    .check();
    rig.finish();
}

/// P-BB-20-3: job state machine record invariants, timestamps, result/error
/// exclusivity, terminal stickiness and failure error preservation.
#[test]
fn p_bb_20_3_state_machine_and_error_records() {
    let mut rig = Rig::direct("t20-sm", "s", None, &[]);
    let mut client = rig.client();
    bb_property(
        "P-BB-20-3",
        5,
        gens::tuple((
            gens::u32_range(1..=4),
            gens::u32_range(0..=8),
            gens::bool(),
        )),
        |_cx, (steps, step_ms, named)| {
            let mut params = json!({ "steps": steps, "step_ms": step_ms });
            if named {
                params["job_name"] = json!("state-job");
            }
            let reply = submit_bg(&mut client, "P-BB-20-3", "daemon.selftest", params);
            let id = reply["job_id"].as_str().expect("job id").to_string();
            let done = wait_job(&mut client, "P-BB-20-3", &id);
            prop_assert_eq!(done["state"].as_str(), Some("succeeded"));
            prop_assert_eq!(done["progress"].as_f64(), Some(1.0));
            prop_assert_eq!(done["frames_done"].as_u64(), Some(u64::from(steps)));
            prop_assert_eq!(done["total_frames"].as_u64(), Some(u64::from(steps)));
            // daemon.selftest records each step as `frame` via record_frame_stage.
            prop_assert_eq!(done["frame"].as_u64(), Some(u64::from(steps)));
            prop_assert_eq!(done["stage"].as_str(), Some("succeeded"));
            prop_assert_eq!(done["cancel_requested"].as_bool(), Some(false));
            prop_assert!(done["queue_position"].is_null());
            let created = done["created_at"].as_f64().expect("created_at");
            let started = done["started_at"].as_f64().expect("started_at");
            let finished = done["finished_at"].as_f64().expect("finished_at");
            prop_assert!(created > 0.0);
            prop_assert!(started + 0.01 >= created);
            prop_assert!(finished + 0.01 >= started);
            prop_assert!(done["elapsed_ms"].as_f64().is_some_and(|v| v >= 0.0 && v.is_finite()));
            prop_assert!(done["queued_ms"].as_f64().is_some_and(|v| v >= 0.0 && v.is_finite()));
            prop_assert!(done["error"].is_null());
            prop_assert_eq!(done["result"]["steps"].as_u64(), Some(u64::from(steps)));
            prop_assert_eq!(done["result"]["step_ms"].as_u64(), Some(u64::from(step_ms)));
            prop_assert_eq!(done["result"]["gpu"].as_bool(), Some(false));
            // Summary view carries the 18 documented fields and not the detail extras.
            let list = list_jobs(&mut client, "P-BB-20-3", json!({ "limit": 1000 }));
            let summary = list["jobs"]
                .as_array()
                .expect("jobs")
                .iter()
                .find(|j| j["job_id"].as_str() == Some(id.as_str()))
                .expect("job in list");
            for key in [
                "job_id",
                "name",
                "cmd",
                "kind",
                "state",
                "queue_position",
                "progress",
                "frames_done",
                "total_frames",
                "frame",
                "stage",
                "cancel_requested",
                "session_id",
                "created_at",
                "started_at",
                "finished_at",
                "elapsed_ms",
                "queued_ms",
            ] {
                prop_assert!(summary.get(key).is_some(), "P-BB-20-3: summary missing {key}");
            }
            prop_assert!(summary.get("params").is_none());
            prop_assert!(summary.get("result").is_none());
            prop_assert!(summary.get("error").is_none());
            // Terminal state is sticky: a repeat wait returns the same state.
            let again = wait_job_with(&mut client, "P-BB-20-3", &id, json!({ "timeout_ms": 0 }));
            prop_assert_eq!(again["state"].as_str(), Some("succeeded"));
            prop_assert_eq!(again["timed_out"].as_bool(), Some(false));
        },
    )
    .check();

    // Deterministic failing job in the GPU-free daemon: state failed with error preserved.
    let fail = submit_bg(
        &mut client,
        "P-BB-20-3",
        "render.frame",
        json!({ "preset": "workbench", "width": 32, "height": 18 }),
    );
    let fail_id = fail["job_id"].as_str().expect("fail id").to_string();
    let failed = wait_job(&mut client, "P-BB-20-3", &fail_id);
    assert_eq!(failed["state"].as_str(), Some("failed"), "P-BB-20-3: {failed}");
    assert!(failed["progress"].as_f64().is_some_and(|p| p <= 0.99));
    assert!(failed["result"].is_null());
    assert!(failed["error"]["code"].as_str().is_some_and(|s| !s.is_empty()));
    assert!(failed["error"]["message"].as_str().is_some_and(|s| !s.is_empty()));
    assert!(failed["finished_at"].as_f64().is_some());
    let cancel_done = client
        .call("job.cancel", json!({ "job_id": fail_id }))
        .expect("cancel failed")
        .expect_ok("P-BB-20-3")
        .expect("cancel ok");
    assert_eq!(cancel_done["cancelled"].as_bool(), Some(false));
    assert_eq!(cancel_done["state"].as_str(), Some("failed"));
    let still = job_status(&mut client, "P-BB-20-3", &fail_id);
    assert_eq!(still["state"].as_str(), Some("failed"));
    rig.finish();
}

/// P-BB-20-4: cancel queued, running, terminal and unknown/malformed jobs.
#[test]
fn p_bb_20_4_cancel_semantics() {
    let mut rig = Rig::direct("t20-cancel", "s", None, &[]);
    let mut client = rig.client();
    bb_property(
        "P-BB-20-4",
        6,
        gens::tuple((gens::i32_range(0..=4), gens::u32_range(5..=15))),
        |_cx, (target, step_ms)| match target {
            0 => {
                let blocker = submit_bg(
                    &mut client,
                    "P-BB-20-4",
                    "daemon.selftest",
                    json!({ "steps": 40, "step_ms": 20, "job_name": "queued-blocker" }),
                );
                let blocker_id = blocker["job_id"].as_str().expect("blocker id").to_string();
                let _ = wait_job_state(
                    &mut client,
                    "P-BB-20-4",
                    &blocker_id,
                    &["running"],
                    Duration::from_secs(5),
                );
                let victim = submit_bg(
                    &mut client,
                    "P-BB-20-4",
                    "daemon.selftest",
                    json!({ "steps": 2, "step_ms": step_ms }),
                );
                let victim_id = victim["job_id"].as_str().expect("victim id").to_string();
                let before = job_status(&mut client, "P-BB-20-4", &victim_id);
                prop_assert_eq!(before["state"].as_str(), Some("queued"));
                prop_assert_eq!(before["queue_position"].as_u64(), Some(0));
                let reply = client
                    .call("job.cancel", json!({ "job_id": &victim_id }))
                    .expect("cancel call")
                    .expect_ok("P-BB-20-4")
                    .expect("cancel ok");
                prop_assert_eq!(reply["cancelled"].as_bool(), Some(true));
                prop_assert_eq!(reply["state"].as_str(), Some("cancelled"));
                let detail = job_status(&mut client, "P-BB-20-4", &victim_id);
                prop_assert_eq!(detail["state"].as_str(), Some("cancelled"));
                prop_assert!(detail["queue_position"].is_null());
                prop_assert!(detail["started_at"].is_null());
                prop_assert!(detail["finished_at"].as_f64().is_some());
                prop_assert_eq!(detail["cancel_requested"].as_bool(), Some(true));
                prop_assert!(detail["result"].is_null());
                prop_assert_eq!(detail["error"]["code"].as_str(), Some("JOB_CANCELLED"));
                let waited = wait_job(&mut client, "P-BB-20-4", &victim_id);
                prop_assert_eq!(waited["state"].as_str(), Some("cancelled"));
                prop_assert_eq!(waited["timed_out"].as_bool(), Some(false));
                let _ = client
                    .call("job.cancel", json!({ "job_id": &blocker_id }))
                    .expect("cancel blocker");
                let blocker_done = wait_job(&mut client, "P-BB-20-4", &blocker_id);
                prop_assert!(matches!(
                    blocker_done["state"].as_str(),
                    Some("cancelled" | "succeeded")
                ));
            }
            1 => {
                let job = submit_bg(
                    &mut client,
                    "P-BB-20-4",
                    "daemon.selftest",
                    json!({ "steps": 60, "step_ms": step_ms, "job_name": "running-cancel" }),
                );
                let id = job["job_id"].as_str().expect("job id").to_string();
                let _ = wait_job_state(
                    &mut client,
                    "P-BB-20-4",
                    &id,
                    &["running"],
                    Duration::from_secs(5),
                );
                let reply = client
                    .call("job.cancel", json!({ "job_id": &id }))
                    .expect("cancel running")
                    .expect_ok("P-BB-20-4")
                    .expect("cancel running ok");
                let cancelled = reply["cancelled"].as_bool().expect("cancelled bool");
                let state = reply["state"].as_str().expect("state");
                if cancelled {
                    prop_assert_eq!(state, "running");
                    let st = job_status(&mut client, "P-BB-20-4", &id);
                    prop_assert_eq!(st["cancel_requested"].as_bool(), Some(true));
                    prop_assert_eq!(st["stage"].as_str(), Some("cancelling"));
                    let done = wait_job(&mut client, "P-BB-20-4", &id);
                    let final_state = done["state"].as_str().unwrap_or("");
                    prop_assert!(matches!(final_state, "cancelled" | "succeeded"));
                    if final_state == "cancelled" {
                        prop_assert_eq!(done["error"]["code"].as_str(), Some("JOB_CANCELLED"));
                        prop_assert!(done["result"].is_null());
                        prop_assert!(done["progress"].as_f64().is_some_and(|p| p <= 0.99));
                    } else {
                        prop_assert!(done["result"].is_object());
                    }
                    prop_assert!(done["finished_at"].as_f64().is_some());
                    let again = client
                        .call("job.cancel", json!({ "job_id": &id }))
                        .expect("cancel terminal")
                        .expect_ok("P-BB-20-4")
                        .expect("cancel terminal ok");
                    prop_assert_eq!(again["cancelled"].as_bool(), Some(false));
                    prop_assert_eq!(again["state"].as_str(), Some(final_state));
                } else {
                    prop_assert!(matches!(state, "succeeded" | "failed" | "cancelled"));
                }
            }
            2 => {
                let job = submit_bg(
                    &mut client,
                    "P-BB-20-4",
                    "daemon.selftest",
                    json!({ "steps": 1, "step_ms": 0, "job_name": "terminal-ok" }),
                );
                let id = job["job_id"].as_str().expect("job id").to_string();
                let done = wait_job(&mut client, "P-BB-20-4", &id);
                prop_assert_eq!(done["state"].as_str(), Some("succeeded"));
                let reply = client
                    .call("job.cancel", json!({ "job_id": &id }))
                    .expect("cancel succeeded")
                    .expect_ok("P-BB-20-4")
                    .expect("cancel succeeded ok");
                prop_assert_eq!(reply["cancelled"].as_bool(), Some(false));
                prop_assert_eq!(reply["state"].as_str(), Some("succeeded"));
                let st = job_status(&mut client, "P-BB-20-4", &id);
                prop_assert_eq!(st["state"].as_str(), Some("succeeded"));
                prop_assert_eq!(st["result"]["steps"].as_u64(), Some(1));
            }
            3 => {
                let job = submit_bg(
                    &mut client,
                    "P-BB-20-4",
                    "render.frame",
                    json!({ "preset": "workbench", "width": 32, "height": 18 }),
                );
                let id = job["job_id"].as_str().expect("job id").to_string();
                let done = wait_job(&mut client, "P-BB-20-4", &id);
                prop_assert_eq!(done["state"].as_str(), Some("failed"));
                let reply = client
                    .call("job.cancel", json!({ "job_id": &id }))
                    .expect("cancel failed")
                    .expect_ok("P-BB-20-4")
                    .expect("cancel failed ok");
                prop_assert_eq!(reply["cancelled"].as_bool(), Some(false));
                prop_assert_eq!(reply["state"].as_str(), Some("failed"));
                let st = job_status(&mut client, "P-BB-20-4", &id);
                prop_assert_eq!(st["state"].as_str(), Some("failed"));
            }
            _ => {
                let before = list_jobs(&mut client, "P-BB-20-4", json!({ "limit": 1000 }));
                let total = before["total"].as_u64().expect("total");
                let unknown = "job-0000000000000000-999999";
                let _err = client
                    .err(
                        "P-BB-20-4",
                        "job.cancel",
                        json!({ "job_id": unknown }),
                        ErrorCode::NotFound,
                    )
                    .expect("unknown cancel NOT_FOUND");
                let malformed = "job-x";
                let err2 = client
                    .err(
                        "P-BB-20-4",
                        "job.cancel",
                        json!({ "job_id": malformed }),
                        ErrorCode::NotFound,
                    )
                    .expect("malformed cancel NOT_FOUND");
                prop_assert!(err2.fix_hint.is_some_and(|h| !h.is_empty()));
                let _missing = client
                    .err(
                        "P-BB-20-4",
                        "job.cancel",
                        json!({}),
                        ErrorCode::ValidationError,
                    )
                    .expect("missing job_id VALIDATION_ERROR");
                let after = list_jobs(&mut client, "P-BB-20-4", json!({ "limit": 1000 }));
                prop_assert_eq!(after["total"].as_u64(), Some(total));
            }
        },
    )
    .check();
    rig.finish();
}

/// P-BB-20-5: job.wait timeout vs wait-until-done, timeout_ms validation, raw
/// keepalive frames, and a second connection served promptly while waiting.
#[test]
fn p_bb_20_5_job_wait_timeout_and_keepalive() {
    let mut rig = Rig::direct("t20-wait", "s", None, &[]);
    let mut client = rig.client();
    bb_property(
        "P-BB-20-5",
        6,
        gens::tuple((
            gens::u32_range(1..=6),
            gens::u32_range(5..=25),
            gens::u32_range(0..=50),
        )),
        |_cx, (steps, step_ms, wait_ms)| {
            let job = submit_bg(
                &mut client,
                "P-BB-20-5",
                "daemon.selftest",
                json!({ "steps": steps, "step_ms": step_ms }),
            );
            let id = job["job_id"].as_str().expect("job id").to_string();
            let call_start = Instant::now();
            let first = wait_job_with(
                &mut client,
                "P-BB-20-5",
                &id,
                json!({ "timeout_ms": wait_ms }),
            );
            let first_elapsed = call_start.elapsed();
            prop_assert_eq!(first["job_id"].as_str(), Some(id.as_str()));
            let timed_out = first["timed_out"].as_bool().expect("timed_out");
            let state = first["state"].as_str().expect("state");
            if timed_out {
                prop_assert!(matches!(state, "queued" | "running"));
                prop_assert!(first["finished_at"].is_null());
                prop_assert!(
                    first_elapsed.as_millis() + 25 >= u128::from(wait_ms),
                    "P-BB-20-5: timeout returned early"
                );
                let st = job_status(&mut client, "P-BB-20-5", &id);
                prop_assert_eq!(st["cancel_requested"].as_bool(), Some(false));
                prop_assert!(matches!(
                    st["state"].as_str(),
                    Some("queued" | "running" | "succeeded")
                ));
                let done = wait_job(&mut client, "P-BB-20-5", &id);
                prop_assert_eq!(done["timed_out"].as_bool(), Some(false));
                prop_assert_eq!(done["state"].as_str(), Some("succeeded"));
                prop_assert_eq!(done["result"]["steps"].as_u64(), Some(u64::from(steps)));
                prop_assert_eq!(done["progress"].as_f64(), Some(1.0));
            } else {
                prop_assert_eq!(state, "succeeded");
                prop_assert_eq!(first["result"]["steps"].as_u64(), Some(u64::from(steps)));
                prop_assert_eq!(first["progress"].as_f64(), Some(1.0));
            }
        },
    )
    .check();

    // Invalid timeout_ms and unknown job errors.
    for bad in [json!({ "job_id": "job-x", "timeout_ms": -1 }), json!({ "job_id": "job-x", "timeout_ms": 86_400_001 })] {
        let _ = client
            .err("P-BB-20-5", "job.wait", bad, ErrorCode::ValidationError)
            .expect("invalid timeout rejected");
    }
    let _ = client
        .err(
            "P-BB-20-5",
            "job.wait",
            json!({ "job_id": "job-0000000000000000-000001" }),
            ErrorCode::NotFound,
        )
        .expect("unknown wait NOT_FOUND");

    // Raw socket keepalive + non-blocking second connection while waiting.
    let long = submit_bg(
        &mut client,
        "P-BB-20-5",
        "daemon.selftest",
        json!({ "steps": 30, "step_ms": 25 }),
    );
    let long_id = long["job_id"].as_str().expect("long id").to_string();
    let socket = rig.daemon.socket().to_path_buf();
    let token = rig.daemon.token().map(str::to_owned);
    let raw_params = json!({ "job_id": long_id });
    let raw_handle = std::thread::spawn(move || {
        raw_wait_at(&socket, token, raw_params, Duration::from_secs(15))
    });
    let ping_start = Instant::now();
    let ping = client
        .call("session.ping", json!({}))
        .expect("ping call")
        .expect_ok("P-BB-20-5")
        .expect("ping ok");
    assert_eq!(ping["pong"].as_bool(), Some(true));
    let st = job_status(&mut client, "P-BB-20-5", &long_id);
    assert!(
        ping_start.elapsed() < Duration::from_millis(400),
        "P-BB-20-5: control plane slow while job.wait streams"
    );
    assert!(
        matches!(st["state"].as_str(), Some("queued" | "running")),
        "P-BB-20-5: job already finished before control-plane probe: {st}"
    );
    let raw = raw_handle.join().expect("raw wait thread");
    assert_eq!(raw.response["ok"].as_bool(), Some(true));
    let result = &raw.response["result"];
    assert_eq!(result["state"].as_str(), Some("succeeded"));
    assert_eq!(result["timed_out"].as_bool(), Some(false));
    assert_eq!(result["result"]["steps"].as_u64(), Some(30));
    assert!(raw.keepalives >= 1, "P-BB-20-5: expected keepalive frames, got none");
    assert!(
        raw.first_keepalive_ms.is_some_and(|ms| ms >= 150),
        "P-BB-20-5: first keepalive too early: {:?}",
        raw.first_keepalive_ms
    );
    assert!(raw.events.is_empty(), "P-BB-20-5: non-streaming wait emitted events");
    assert!(raw.elapsed_ms >= 500);
    rig.finish();
}

/// P-BB-20-6: stream_progress event contract (backlog + live, monotonic progress,
/// exactly one terminal event), non-streaming silence, terminal replay and
/// queued-cancel terminal event.
#[test]
fn p_bb_20_6_stream_progress_events() {
    let mut rig = Rig::direct("t20-stream", "s", None, &[]);
    let mut client = rig.client();
    let mut last_id = String::new();
    bb_property(
        "P-BB-20-6",
        5,
        gens::tuple((gens::u32_range(1..=5), gens::u32_range(0..=10))),
        |_cx, (steps, step_ms)| {
            let job = submit_bg(
                &mut client,
                "P-BB-20-6",
                "daemon.selftest",
                json!({ "steps": steps, "step_ms": step_ms, "job_name": "streamed" }),
            );
            let id = job["job_id"].as_str().expect("job id").to_string();
            let _ = client.progress.drain(..);
            let done = wait_job_with(
                &mut client,
                "P-BB-20-6",
                &id,
                json!({ "stream_progress": true }),
            );
            let events: Vec<Value> = std::mem::take(&mut client.progress);
            prop_assert!(!events.is_empty(), "P-BB-20-6: no progress events");
            prop_assert_eq!(done["timed_out"].as_bool(), Some(false));
            prop_assert_eq!(done["state"].as_str(), Some("succeeded"));
            prop_assert_eq!(done["result"]["steps"].as_u64(), Some(u64::from(steps)));
            let mut prev_done = 0u64;
            let mut prev_progress = 0.0f64;
            let mut step_events = 0usize;
            let mut terminal_events = 0usize;
            let mut saw_running = false;
            for (idx, event) in events.iter().enumerate() {
                prop_assert_eq!(event["job_id"].as_str(), Some(id.as_str()));
                let stage = event["stage"].as_str().expect("stage");
                let frames_done = event["frames_done"].as_u64().expect("frames_done");
                let total_frames = event["total_frames"].as_u64().expect("total_frames");
                let progress = event["progress"].as_f64().expect("progress");
                prop_assert!(event["frame"].as_i64().is_some());
                prop_assert!((0.0..=1.0).contains(&progress));
                prop_assert!(frames_done >= prev_done);
                prop_assert!(progress + 1e-6 >= prev_progress);
                if idx == 0 {
                    prop_assert_eq!(stage, "queued");
                    prop_assert_eq!(frames_done, 0);
                }
                match stage {
                    "running" => saw_running = true,
                    "step" => {
                        prop_assert!(saw_running);
                        prop_assert_eq!(event["frame"].as_u64(), Some(frames_done));
                        step_events += 1;
                    }
                    "succeeded" => {
                        terminal_events += 1;
                        prop_assert_eq!(idx, events.len() - 1);
                        prop_assert_eq!(progress, 1.0);
                        prop_assert_eq!(frames_done, u64::from(steps));
                        prop_assert_eq!(total_frames, u64::from(steps));
                        prop_assert_eq!(event["frame"].as_u64(), Some(total_frames));
                    }
                    "failed" | "cancelled" => prop_assert!(false, "unexpected terminal {stage}"),
                    _ => {}
                }
                prev_done = frames_done;
                prev_progress = progress;
            }
            prop_assert!(saw_running, "P-BB-20-6: no running event");
            prop_assert_eq!(step_events, steps as usize);
            prop_assert_eq!(terminal_events, 1);
            last_id = id;
        },
    )
    .check();

    // Non-streaming wait emits no ProgressEvent frames.
    let quiet = submit_bg(
        &mut client,
        "P-BB-20-6",
        "daemon.selftest",
        json!({ "steps": 2, "step_ms": 5 }),
    );
    let quiet_id = quiet["job_id"].as_str().expect("quiet id").to_string();
    let _ = client.progress.drain(..);
    let _ = wait_job_with(&mut client, "P-BB-20-6", &quiet_id, json!({}));
    assert!(client.progress.is_empty(), "P-BB-20-6: non-streaming wait emitted events");

    // Streaming an already-terminal job replays its terminal history.
    let mut replay_client = rig.client();
    let _ = replay_client.progress.drain(..);
    let replay = wait_job_with(
        &mut replay_client,
        "P-BB-20-6",
        &last_id,
        json!({ "stream_progress": true }),
    );
    let replay_events: Vec<Value> = std::mem::take(&mut replay_client.progress);
    assert!(!replay_events.is_empty(), "P-BB-20-6: terminal replay had no events");
    let last = replay_events.last().expect("last event");
    assert_eq!(last["stage"].as_str(), Some("succeeded"));
    assert_eq!(
        replay_events
            .iter()
            .filter(|e| e["stage"].as_str() == Some("succeeded"))
            .count(),
        1
    );
    assert_eq!(replay["state"].as_str(), Some("succeeded"));
    assert_eq!(replay["timed_out"].as_bool(), Some(false));

    // A queued cancel emits exactly one terminal cancelled event.
    let blocker = submit_bg(
        &mut client,
        "P-BB-20-6",
        "daemon.selftest",
        json!({ "steps": 60, "step_ms": 15 }),
    );
    let blocker_id = blocker["job_id"].as_str().expect("blocker id").to_string();
    let _ = wait_job_state(
        &mut client,
        "P-BB-20-6",
        &blocker_id,
        &["running"],
        Duration::from_secs(5),
    );
    let victim = submit_bg(
        &mut client,
        "P-BB-20-6",
        "daemon.selftest",
        json!({ "steps": 2, "step_ms": 0 }),
    );
    let victim_id = victim["job_id"].as_str().expect("victim id").to_string();
    let _ = client
        .call("job.cancel", json!({ "job_id": &victim_id }))
        .expect("cancel victim")
        .expect_ok("P-BB-20-6")
        .expect("cancel victim ok");
    let mut cancel_client = rig.client();
    let _ = cancel_client.progress.drain(..);
    let cancelled = wait_job_with(
        &mut cancel_client,
        "P-BB-20-6",
        &victim_id,
        json!({ "stream_progress": true }),
    );
    let cancel_events: Vec<Value> = std::mem::take(&mut cancel_client.progress);
    assert_eq!(cancelled["state"].as_str(), Some("cancelled"));
    assert_eq!(
        cancel_events
            .iter()
            .filter(|e| matches!(e["stage"].as_str(), Some("succeeded" | "failed" | "cancelled")))
            .count(),
        1,
        "P-BB-20-6: cancelled job must have one terminal event: {cancel_events:?}"
    );
    let last = cancel_events.last().expect("cancel last event");
    assert_eq!(last["stage"].as_str(), Some("cancelled"));
    let _ = client
        .call("job.cancel", json!({ "job_id": &blocker_id }))
        .expect("cancel blocker");
    let _ = wait_job(&mut client, "P-BB-20-6", &blocker_id);
    rig.finish();
}

/// P-BB-20-7: control plane and CLI status stay responsive during a running job,
/// job.* CLI subcommands work, session.shutdown stops the daemon cleanly and a
/// restart comes up fresh.
#[test]
fn p_bb_20_7_nonblocking_control_plane_and_restart() {
    let mut rig = Rig::supervised("t20-nonblock", "nb");
    let mut client = rig.client();
    let long = submit_bg(
        &mut client,
        "P-BB-20-7",
        "daemon.selftest",
        json!({ "steps": 150, "step_ms": 20, "job_name": "long" }),
    );
    let id = long["job_id"].as_str().expect("long id").to_string();
    let _ = wait_job_state(
        &mut client,
        "P-BB-20-7",
        &id,
        &["running"],
        Duration::from_secs(5),
    );

    let mut probe = rig.client();
    let ping = probe
        .call("session.ping", json!({}))
        .expect("ping")
        .expect_ok("P-BB-20-7")
        .expect("ping ok");
    assert_eq!(ping["pong"].as_bool(), Some(true));
    assert_eq!(ping["running"]["command"].as_str(), Some("daemon.selftest"));
    assert_eq!(ping["running"]["job_id"].as_str(), Some(id.as_str()));
    assert!(ping["running"]["stage"].as_str().is_some());

    for (cmd, params) in [
        ("session.ping", json!({})),
        ("job.status", json!({ "job_id": &id })),
        ("job.list", json!({ "limit": 100 })),
        ("config.get", json!({})),
    ] {
        let start = Instant::now();
        let _ = probe
            .call(cmd, params)
            .unwrap_or_else(|e| panic!("P-BB-20-7: {cmd}: {e}"))
            .expect_ok("P-BB-20-7")
            .unwrap_or_else(|e| panic!("P-BB-20-7: {cmd}: {e}"));
        assert!(
            start.elapsed() < Duration::from_millis(400),
            "P-BB-20-7: {cmd} blocked behind running job"
        );
    }
    let st = job_status(&mut probe, "P-BB-20-7", &id);
    assert_eq!(st["state"].as_str(), Some("running"));

    // CLI status and job commands work through the supervised session record.
    let status_out = rig.sb.ba(&["--session", "nb", "status"]).expect("cli status");
    status_out.assert_ok("P-BB-20-7");
    assert!(
        status_out.elapsed < Duration::from_secs(2),
        "P-BB-20-7: CLI status blocked: {:?}",
        status_out.elapsed
    );
    let status = status_out.json().expect("status json");
    assert_eq!(status["running"]["command"].as_str(), Some("daemon.selftest"));
    assert_eq!(status["running"]["job_id"].as_str(), Some(id.as_str()));
    assert_eq!(status["engine"].as_str(), Some("ba-daemon"));
    let st_after = job_status(&mut probe, "P-BB-20-7", &id);
    assert!(
        matches!(st_after["state"].as_str(), Some("queued" | "running")),
        "P-BB-20-7: job ended before CLI status returned: {st_after}"
    );
    let list_out = rig
        .sb
        .ba_session("nb", &["job.list", "--json", "{}"])
        .expect("cli job.list");
    list_out.assert_ok("P-BB-20-7");
    let list_json = list_out.result().expect("job.list result");
    let listed = list_json["jobs"]
        .as_array()
        .expect("jobs array")
        .iter()
        .any(|j| j["job_id"].as_str() == Some(id.as_str()));
    assert!(listed, "P-BB-20-7: running job missing from CLI job.list: {list_json}");
    let status_cli = rig
        .sb
        .ba_session("nb", &["job.status", "--job_id", &id])
        .expect("cli job.status");
    status_cli.assert_ok("P-BB-20-7");
    let wait_cli = rig
        .sb
        .ba_session("nb", &["job.wait", "--job_id", &id, "--timeout_ms", "10"])
        .expect("cli job.wait");
    wait_cli.assert_ok("P-BB-20-7");
    let waited = wait_cli.result().expect("job.wait result");
    assert_eq!(waited["timed_out"].as_bool(), Some(true));
    assert_eq!(waited["state"].as_str(), Some("running"));

    // Queued second job behind the blocker, then shutdown cancels and exits cleanly.
    let queued = submit_bg(
        &mut client,
        "P-BB-20-7",
        "daemon.selftest",
        json!({ "steps": 1, "step_ms": 0 }),
    );
    let queued_id = queued["job_id"].as_str().expect("queued id").to_string();
    let qst = job_status(&mut client, "P-BB-20-7", &queued_id);
    assert_eq!(qst["state"].as_str(), Some("queued"));
    assert_eq!(qst["queue_position"].as_u64(), Some(0));
    let mut ctl = rig.client();
    let bye = ctl
        .call("session.shutdown", json!({}))
        .expect("shutdown")
        .expect_ok("P-BB-20-7")
        .expect("shutdown ok");
    assert_eq!(bye["bye"].as_bool(), Some(true));
    assert_eq!(bye["session_id"].as_str(), Some("nb"));
    let socket = rig.daemon.socket().to_path_buf();
    wait_path_gone(&socket, Duration::from_secs(10)).expect("socket removed on shutdown");
    assert!(rig.daemon.wait_exit(Duration::from_secs(10)), "daemon did not exit");
    rig.finish();

    // Restart the same session in the same sandbox: fresh job history and new incarnation.
    let mut restarted = Daemon::start_in(&rig.sb, DaemonOpts::direct("nb"))
        .expect("restart direct daemon");
    let mut c2 = restarted.client().expect("restart client");
    c2.set_timeout(Duration::from_secs(10));
    let empty = list_jobs(&mut c2, "P-BB-20-7", json!({ "limit": 1000 }));
    assert_eq!(empty["total"].as_u64(), Some(0));
    let _old = c2
        .err(
            "P-BB-20-7",
            "job.status",
            json!({ "job_id": &id }),
            ErrorCode::NotFound,
        )
        .expect("old job id NOT_FOUND after restart");
    let fresh = submit_bg(
        &mut c2,
        "P-BB-20-7",
        "daemon.selftest",
        json!({ "steps": 1, "step_ms": 0 }),
    );
    let fresh_id = fresh["job_id"].as_str().expect("fresh id");
    let (old_inc, _) = parse_job_id(&id).expect("old id shape");
    let (new_inc, _) = parse_job_id(fresh_id).expect("new id shape");
    assert_ne!(old_inc, new_inc, "P-BB-20-7: incarnation reused after restart");
    let done = wait_job(&mut c2, "P-BB-20-7", fresh_id);
    assert_eq!(done["state"].as_str(), Some("succeeded"));
    restarted.finish().expect("restart clean stop");
}

/// P-BB-20-9: job id incarnation/uniqueness, malformed and foreign id errors,
/// unknown job command hints, and fresh ids after a daemon restart.
#[test]
fn p_bb_20_9_job_ids_incarnation_and_malformed() {
    let mut rig = Rig::direct("t20-ids", "ids", None, &[]);
    let mut client = rig.client();
    let mut ids = Vec::new();
    for _ in 0..3 {
        let reply = submit_bg(
            &mut client,
            "P-BB-20-9",
            "daemon.selftest",
            json!({ "steps": 1, "step_ms": 0 }),
        );
        ids.push(reply["job_id"].as_str().expect("job id").to_string());
    }
    let mut inc0 = "";
    let mut last_seq = 0u64;
    for (i, id) in ids.iter().enumerate() {
        let (inc, seq) = parse_job_id(id).unwrap_or_else(|| panic!("P-BB-20-9: bad id {id}"));
        if i == 0 {
            inc0 = inc;
        } else {
            assert_eq!(inc, inc0, "P-BB-20-9: incarnation changed within one daemon");
            assert_eq!(seq, last_seq + 1, "P-BB-20-9: sequence not monotonic");
        }
        last_seq = seq;
    }
    let old_id = ids[0].clone();
    for id in &ids {
        let done = wait_job(&mut client, "P-BB-20-9", id);
        assert_eq!(done["state"].as_str(), Some("succeeded"));
    }

    rig.daemon.finish().expect("first daemon clean stop");
    let restarted = Daemon::start_in(&rig.sb, DaemonOpts::direct("ids")).expect("restart direct");
    rig.daemon = restarted;
    let mut client2 = rig.client();

    let empty = list_jobs(&mut client2, "P-BB-20-9", json!({ "limit": 1000 }));
    assert_eq!(empty["total"].as_u64(), Some(0));
    for cmd in ["job.status", "job.wait", "job.cancel"] {
        let err = client2
            .err("P-BB-20-9", cmd, json!({ "job_id": &old_id }), ErrorCode::NotFound)
            .unwrap_or_else(|e| panic!("P-BB-20-9: old id {cmd}: {e}"));
        assert!(
            err.fix_hint.as_deref().is_some_and(|h| !h.is_empty()),
            "P-BB-20-9: missing hint for old id"
        );
    }
    let long_id = format!("job-{}", "a".repeat(500));
    for bad in ["job-x", "job-abcdef-def", "job-0000000000000000-1", &long_id] {
        let err = client2
            .err("P-BB-20-9", "job.status", json!({ "job_id": bad }), ErrorCode::NotFound)
            .expect("malformed id NOT_FOUND");
        assert!(
            err.fix_hint.as_deref().is_some_and(|h| !h.is_empty()),
            "P-BB-20-9: malformed id hint missing"
        );
    }
    let missing = client2
        .err("P-BB-20-9", "job.status", json!({}), ErrorCode::ValidationError)
        .expect("missing job_id");
    assert!(missing.message.contains("params.job_id"));
    let unknown = client2
        .err("P-BB-20-9", "job.bogus", json!({}), ErrorCode::UnknownCommand)
        .expect("unknown job command");
    assert!(unknown.fix_hint.as_deref().is_some_and(|h| !h.is_empty()));

    let fresh = submit_bg(
        &mut client2,
        "P-BB-20-9",
        "daemon.selftest",
        json!({ "steps": 1, "step_ms": 0 }),
    );
    let fresh_id = fresh["job_id"].as_str().expect("fresh id");
    let (fresh_inc, fresh_seq) = parse_job_id(fresh_id).expect("fresh id shape");
    assert_ne!(fresh_inc, inc0, "P-BB-20-9: incarnation must be per boot");
    assert_eq!(fresh_seq, 1, "P-BB-20-9: fresh daemon sequence starts at 1");
    let _ = wait_job(&mut client2, "P-BB-20-9", fresh_id);
    rig.finish();
}

/// P-BB-20-10: --max-jobs retention cap floor of 8, newest-first order, oldest
/// terminal trimming, and active jobs never trimmed.
#[test]
fn p_bb_20_10_retention_cap_and_trim_order() {
    for cap in [1usize, 3, 8, 12] {
        let expected = cap.max(8);
        let mut rig = Rig::direct(&format!("t20-cap-{cap}"), "cap", Some(cap), &[]);
        let mut client = rig.client();
        let total_submit = expected + 2;
        let mut ids = Vec::new();
        for i in 0..total_submit {
            let name = format!("j{i}");
            let reply = submit_bg(
                &mut client,
                "P-BB-20-10",
                "daemon.selftest",
                json!({ "steps": 1, "step_ms": 0, "job_name": name }),
            );
            let id = reply["job_id"].as_str().expect("job id").to_string();
            let done = wait_job(&mut client, "P-BB-20-10", &id);
            assert_eq!(done["state"].as_str(), Some("succeeded"));
            ids.push(id);
        }
        let list = list_jobs(&mut client, "P-BB-20-10", json!({ "limit": 1000 }));
        assert_eq!(list["total"].as_u64(), Some(expected as u64), "P-BB-20-10 cap={cap}");
        assert_eq!(list["count"].as_u64(), Some(expected as u64));
        assert_eq!(list["matched"].as_u64(), Some(expected as u64));
        let jobs = list["jobs"].as_array().expect("jobs");
        let got_names: Vec<&str> = jobs.iter().filter_map(|j| j["name"].as_str()).collect();
        let expected_names: Vec<String> = (2..total_submit).rev().map(|i| format!("j{i}")).collect();
        let expected_refs: Vec<&str> = expected_names.iter().map(String::as_str).collect();
        assert_eq!(got_names, expected_refs, "P-BB-20-10 cap={cap}: trim order");
        for dropped in &ids[..2] {
            let _ = client
                .err(
                    "P-BB-20-10",
                    "job.status",
                    json!({ "job_id": dropped }),
                    ErrorCode::NotFound,
                )
                .expect("trimmed job NOT_FOUND");
        }
        rig.finish();
    }

    // Active jobs pin retention: a running blocker is never trimmed, while queued
    // cancels count as terminal records and trim the oldest terminal first.
    let mut rig = Rig::direct("t20-cap-active", "act", Some(8), &[]);
    let mut client = rig.client();
    let blocker = submit_bg(
        &mut client,
        "P-BB-20-10",
        "daemon.selftest",
        json!({ "steps": 60, "step_ms": 20, "job_name": "blocker" }),
    );
    let blocker_id = blocker["job_id"].as_str().expect("blocker id").to_string();
    let _ = wait_job_state(
        &mut client,
        "P-BB-20-10",
        &blocker_id,
        &["running"],
        Duration::from_secs(5),
    );
    let mut cancelled = Vec::new();
    for i in 0..10 {
        let reply = submit_bg(
            &mut client,
            "P-BB-20-10",
            "daemon.selftest",
            json!({ "steps": 1, "step_ms": 0, "job_name": format!("q{i}") }),
        );
        let id = reply["job_id"].as_str().expect("queued id").to_string();
        let cancel = client
            .call("job.cancel", json!({ "job_id": &id }))
            .expect("cancel queued")
            .expect_ok("P-BB-20-10")
            .expect("cancel ok");
        assert_eq!(cancel["state"].as_str(), Some("cancelled"));
        cancelled.push(id);
    }
    let list = list_jobs(&mut client, "P-BB-20-10", json!({ "limit": 1000 }));
    assert_eq!(list["total"].as_u64(), Some(8), "P-BB-20-10: active+terminal retention");
    let present: Vec<&str> = list["jobs"]
        .as_array()
        .expect("jobs")
        .iter()
        .filter_map(|j| j["job_id"].as_str())
        .collect();
    assert!(present.contains(&blocker_id.as_str()), "P-BB-20-10: active job was trimmed");
    for old in &cancelled[..3] {
        assert!(!present.contains(&old.as_str()), "P-BB-20-10: oldest terminal not trimmed");
    }
    for kept in &cancelled[3..] {
        assert!(present.contains(&kept.as_str()), "P-BB-20-10: newest terminal missing");
    }
    let _ = client
        .call("job.cancel", json!({ "job_id": &blocker_id }))
        .expect("cancel blocker");
    let _ = wait_job(&mut client, "P-BB-20-10", &blocker_id);
    let extra = submit_bg(
        &mut client,
        "P-BB-20-10",
        "daemon.selftest",
        json!({ "steps": 1, "step_ms": 0, "job_name": "final" }),
    );
    let extra_id = extra["job_id"].as_str().expect("extra id");
    let _ = wait_job(&mut client, "P-BB-20-10", extra_id);
    let list2 = list_jobs(&mut client, "P-BB-20-10", json!({ "limit": 1000 }));
    assert_eq!(list2["total"].as_u64(), Some(8));
    let present2: Vec<&str> = list2["jobs"]
        .as_array()
        .expect("jobs")
        .iter()
        .filter_map(|j| j["job_id"].as_str())
        .collect();
    assert!(present2.contains(&extra_id));
    assert!(!present2.contains(&blocker_id.as_str()), "P-BB-20-10: oldest terminal retained");
    rig.finish();
}

/// P-BB-20-11: validation/error surface for job.* over raw socket and CLI,
/// exit-code mapping, and the documented job record field sets.
#[test]
fn p_bb_20_11_validation_and_error_surface() {
    let mut rig = Rig::supervised("t20-val", "val");
    let mut client = rig.client();
    let cases: Vec<(&str, Value, ErrorCode)> = vec![
        ("job.status", json!({}), ErrorCode::ValidationError),
        ("job.status", json!({ "job_id": 7 }), ErrorCode::ValidationError),
        ("job.list", json!({ "limit": 0 }), ErrorCode::ValidationError),
        ("job.list", json!({ "limit": 1001 }), ErrorCode::ValidationError),
        ("job.list", json!({ "state": "bogus" }), ErrorCode::ValidationError),
        ("job.list", json!({ "unknown_key": 1 }), ErrorCode::ValidationError),
        ("job.list", json!({ "background": true }), ErrorCode::ValidationError),
        ("job.wait", json!({ "job_id": "job-x", "timeout_ms": -1 }), ErrorCode::ValidationError),
        ("job.cancel", json!({ "job_id": "job-x", "job_name": "n" }), ErrorCode::ValidationError),
        ("job.bogus", json!({}), ErrorCode::UnknownCommand),
        ("totally.bogus", json!({}), ErrorCode::UnknownCommand),
    ];
    for (cmd, params, code) in cases {
        let err = client
            .err("P-BB-20-11", cmd, params, code)
            .unwrap_or_else(|e| panic!("P-BB-20-11: {cmd} expected {code}: {e}"));
        assert!(!err.message.trim().is_empty());
        assert!(err.fix_hint.as_deref().is_some_and(|h| !h.is_empty()));
    }

    let job = submit_bg(
        &mut client,
        "P-BB-20-11",
        "daemon.selftest",
        json!({ "steps": 2, "step_ms": 1, "job_name": "validated" }),
    );
    let id = job["job_id"].as_str().expect("job id").to_string();
    let done = wait_job(&mut client, "P-BB-20-11", &id);
    let detail_keys = [
        "job_id",
        "name",
        "cmd",
        "kind",
        "state",
        "queue_position",
        "progress",
        "frames_done",
        "total_frames",
        "frame",
        "stage",
        "cancel_requested",
        "session_id",
        "created_at",
        "started_at",
        "finished_at",
        "elapsed_ms",
        "queued_ms",
        "params",
        "result",
        "error",
    ];
    for key in detail_keys {
        assert!(done.get(key).is_some(), "P-BB-20-11: detail missing {key}: {done}");
    }
    assert!(done["params"].is_object());
    assert!(done["result"].is_object());
    assert!(done["error"].is_null());
    let summary = list_jobs(&mut client, "P-BB-20-11", json!({ "limit": 100 }));
    let row = summary["jobs"]
        .as_array()
        .expect("jobs")
        .iter()
        .find(|j| j["job_id"].as_str() == Some(id.as_str()))
        .expect("summary row");
    assert!(row["queue_position"].is_null());
    assert!(row["progress"].as_f64().is_some());
    assert!(row["cancel_requested"].is_boolean());

    // CLI exit-code mapping and error envelope codes.
    let missing = rig.sb.ba_session("val", &["job.status"]).expect("cli missing");
    missing.assert_exit("P-BB-20-11", 2);
    assert_eq!(missing.err_code().as_deref(), Some("VALIDATION_ERROR"));
    let nf = rig
        .sb
        .ba_session("val", &["job.status", "--job_id", "job-0000000000000000-000001"])
        .expect("cli nf");
    nf.assert_exit("P-BB-20-11", 3);
    assert_eq!(nf.err_code().as_deref(), Some("NOT_FOUND"));
    let bad_limit = rig
        .sb
        .ba_session("val", &["job.list", "--limit", "0"])
        .expect("cli limit");
    bad_limit.assert_exit("P-BB-20-11", 2);
    assert_eq!(bad_limit.err_code().as_deref(), Some("VALIDATION_ERROR"));
    let bg_flag = rig
        .sb
        .ba_session("val", &["job.list", "--background"])
        .expect("cli bg");
    bg_flag.assert_exit("P-BB-20-11", 2);
    assert_eq!(bg_flag.err_code().as_deref(), Some("VALIDATION_ERROR"));
    let bogus_cmd = rig.sb.ba_session("val", &["job.bogus"]).expect("cli bogus");
    bogus_cmd.assert_exit("P-BB-20-11", 2);
    assert_eq!(bogus_cmd.err_code().as_deref(), Some("UNKNOWN_COMMAND"));
    let missing_sess = rig
        .sb
        .ba(&["--session", "no-such-session", "--no-start", "job.list"])
        .expect("cli missing session");
    missing_sess.assert_exit("P-BB-20-11", 3);
    assert_eq!(missing_sess.err_code().as_deref(), Some("NOT_FOUND"));
    let ok_wait = rig
        .sb
        .ba_session("val", &["job.wait", "--job_id", &id, "--timeout_ms", "0"])
        .expect("cli wait");
    ok_wait.assert_ok("P-BB-20-11");
    let waited = ok_wait.result().expect("cli wait result");
    assert_eq!(waited["timed_out"].as_bool(), Some(false));
    assert_eq!(waited["state"].as_str(), Some("succeeded"));
    let ok_cancel = rig
        .sb
        .ba_session("val", &["job.cancel", "--job_id", &id])
        .expect("cli cancel");
    ok_cancel.assert_ok("P-BB-20-11");
    let cancel_json = ok_cancel.result().expect("cli cancel result");
    assert_eq!(cancel_json["cancelled"].as_bool(), Some(false));
    rig.finish();
}

/// P-BB-20-12: ba gpu run slot admission, gpu_wait JSON, BA_GPU_SLOT_HELD, exit
/// code propagation, priority order, dead-ticket cleanup and argument errors.
#[test]
fn p_bb_20_12_gpu_run_slot_queue_and_failures() {
    let sb = Sandbox::new("t20-gpu-run").expect("sandbox");
    let prefix = sb.gpu_slot_prefix.clone();
    let guard = acquire_gpu_slot(&prefix, 1).expect("hold slot 1");
    let slot_path = guard.path.clone();
    assert_eq!(slot_path, PathBuf::from(format!("{}-1.lock", prefix.display())));

    let dir = sb.path("gpu-run");
    let marker = sb.path("started.txt");
    let script = format!(
        "printf '%s' \"$BA_GPU_SLOT_HELD\"; printf started > '{}'; exit 23",
        marker.display()
    );
    let mut run = spawn_ba(
        &sb,
        &["--session", "A", "gpu", "run", "--", "sh", "-c", &script],
        &[("BAKU_GPU_SLOTS", "1")],
        &dir,
        "first",
    );
    let err_text = wait_file_contains(
        &run.stderr,
        "\"stage\":\"gpu_wait\"",
        10,
        "first waiter gpu_wait line",
    );
    assert!(run.child.try_wait().expect("try_wait").is_none());
    assert!(!marker.exists(), "P-BB-20-12: child ran while slot was held");
    let wait_event = stderr_json_lines(&err_text)
        .into_iter()
        .find(|v| v["stage"].as_str() == Some("gpu_wait"))
        .expect("gpu_wait json");
    assert_eq!(wait_event["session"].as_str(), Some("A"));
    assert_eq!(wait_event["waiting_for"].as_str(), Some("slot"));
    assert_eq!(wait_event["position"].as_u64(), Some(1));
    assert!(wait_event["queued"].as_u64().is_some_and(|q| q >= 1));

    drop(guard);
    let status = wait_child(&mut run.child, 10, "first waiter exits");
    assert_eq!(status.code(), Some(23), "P-BB-20-12: child exit code not propagated");
    let out_text = read_text(&run.stdout);
    assert_eq!(out_text, slot_path.to_string_lossy(), "P-BB-20-12: BA_GPU_SLOT_HELD wrong");
    assert!(marker.exists());
    let err_text = read_text(&run.stderr);
    let running_event = stderr_json_lines(&err_text)
        .into_iter()
        .find(|v| v["stage"].as_str() == Some("running"))
        .expect("running json");
    assert_eq!(running_event["slot"].as_u64(), Some(1));
    assert!(running_event["gpu_wait_ms"].as_f64().is_some_and(|v| v >= 0.0));
    assert!(!is_flock_held(&slot_path), "P-BB-20-12: slot still held after exit");
    let queue_dir = PathBuf::from(format!("{}-queue", prefix.display()));
    assert!(queue_dir.join("admit.lock").exists());
    assert!(queue_dir.join("seq").exists());
    assert!(
        fs::read_dir(&queue_dir)
            .expect("queue dir")
            .flatten()
            .all(|e| !e.file_name().to_string_lossy().ends_with(".ticket")),
        "P-BB-20-12: tickets left behind"
    );
    let st_out = sb
        .ba_env(&["gpu", "status"], &[("BAKU_GPU_SLOTS", Some("1"))])
        .expect("gpu status");
    st_out.assert_ok("P-BB-20-12");
    let st = st_out.json().expect("gpu status json");
    assert_eq!(st["slots"].as_array().map(Vec::len), Some(1));
    assert_eq!(st["slots"][0]["taken"].as_bool(), Some(false));
    assert!(st["slots"][0]["holder"].is_null());
    assert_eq!(st["queue"].as_array().map(Vec::len), Some(0));

    // Nested reservation and bad programs/flags.
    let nested = sb
        .ba_env(
            &["--session", "A", "gpu", "run", "--", "sh", "-c", "true"],
            &[("BAKU_GPU_SLOTS", Some("1")), ("BA_GPU_SLOT_HELD", Some("/tmp/held"))],
        )
        .expect("nested run");
    nested.assert_exit("P-BB-20-12", 2);
    assert_eq!(nested.err_code().as_deref(), Some("VALIDATION_ERROR"));
    let ba_s = sb.bins.ba.to_string_lossy().into_owned();
    let reject_ba = sb
        .ba_env(&["gpu", "run", "--", &ba_s], &[("BAKU_GPU_SLOTS", Some("1"))])
        .expect("reject ba");
    reject_ba.assert_exit("P-BB-20-12", 2);
    assert_eq!(reject_ba.err_code().as_deref(), Some("VALIDATION_ERROR"));
    let daemon_s = sb.bins.daemon.to_string_lossy().into_owned();
    let reject_daemon = sb
        .ba_env(&["gpu", "run", "--", &daemon_s], &[("BAKU_GPU_SLOTS", Some("1"))])
        .expect("reject daemon");
    reject_daemon.assert_exit("P-BB-20-12", 2);
    assert_eq!(reject_daemon.err_code().as_deref(), Some("VALIDATION_ERROR"));
    let usage = sb.ba_env(&["gpu"], &[("BAKU_GPU_SLOTS", Some("1"))]).expect("gpu usage");
    usage.assert_exit("P-BB-20-12", 2);
    assert_eq!(usage.err_code().as_deref(), Some("PARSE_ERROR"));
    let usage_run = sb
        .ba_env(&["gpu", "run"], &[("BAKU_GPU_SLOTS", Some("1"))])
        .expect("gpu run usage");
    usage_run.assert_exit("P-BB-20-12", 2);
    assert_eq!(usage_run.err_code().as_deref(), Some("PARSE_ERROR"));
    let missing_prog = sb
        .ba_env(
            &["gpu", "run", "--", "/no/such/baku-program-xyz"],
            &[("BAKU_GPU_SLOTS", Some("1"))],
        )
        .expect("missing program");
    missing_prog.assert_exit("P-BB-20-12", 1);
    assert_eq!(missing_prog.err_code().as_deref(), Some("INTERNAL_ERROR"));

    // gpu_slots=0 disables admission entirely.
    let unlimited = sb
        .ba_env(
            &["gpu", "run", "--", "sh", "-c", "printf '%s' \"$BA_GPU_SLOT_HELD\""],
            &[("BAKU_GPU_SLOTS", Some("0"))],
        )
        .expect("unlimited gpu run");
    unlimited.assert_ok("P-BB-20-12");
    assert_eq!(unlimited.stdout, "");
    let unlimited_running = stderr_json_lines(&unlimited.stderr)
        .into_iter()
        .find(|v| v["stage"].as_str() == Some("running"))
        .expect("unlimited running json");
    assert!(unlimited_running["slot"].is_null());
    assert_eq!(unlimited_running["gpu_wait_ms"].as_f64(), Some(0.0));

    // Priority admission and dead unlocked ticket cleanup under a held slot.
    let prio_prefix = sb.path("prio-prefix");
    let prio_prefix_s = prio_prefix.to_string_lossy().into_owned();
    let cfg_path = sb.write_file(
        "prio.json",
        r#"{"gpu_slots":1,"gpu_priority":{"high":10,"low":-5}}"#,
    )
    .expect("write config");
    let cfg_s = cfg_path.to_string_lossy().into_owned();
    let guard2 = acquire_gpu_slot(&prio_prefix, 1).expect("hold prio slot");
    let guard2_path = guard2.path.clone();
    let prio_queue = PathBuf::from(format!("{}-queue", prio_prefix.display()));
    fs::create_dir_all(&prio_queue).expect("prio queue dir");
    let dead_ticket = prio_queue.join("100-00000000000000000999.ticket");
    fs::write(&dead_ticket, b"{}").expect("write dead ticket");
    let env = [
        ("BAKU_GPU_SLOTS", "1"),
        ("BAKU_CONFIG", cfg_s.as_str()),
        ("BAKU_GPU_SLOT_PREFIX", prio_prefix_s.as_str()),
    ];
    let dir2 = sb.path("gpu-prio");
    let mut low = spawn_ba(
        &sb,
        &["--session", "low", "gpu", "run", "--", "sh", "-c", "echo low >> order.txt"],
        &env,
        &dir2,
        "low",
    );
    let low_err = wait_file_contains(&low.stderr, "\"stage\":\"gpu_wait\"", 10, "low gpu_wait");
    let low_wait = stderr_json_lines(&low_err)
        .into_iter()
        .find(|v| v["stage"].as_str() == Some("gpu_wait"))
        .expect("low gpu_wait json");
    assert_eq!(low_wait["session"].as_str(), Some("low"));
    wait_path_gone(&dead_ticket, Duration::from_secs(5)).expect("dead ticket cleaned up");
    let mut high = spawn_ba(
        &sb,
        &["--session", "high", "gpu", "run", "--", "sh", "-c", "echo high >> order.txt"],
        &env,
        &dir2,
        "high",
    );
    let high_err = wait_file_contains(&high.stderr, "\"stage\":\"gpu_wait\"", 10, "high gpu_wait");
    let high_wait = stderr_json_lines(&high_err)
        .into_iter()
        .find(|v| v["stage"].as_str() == Some("gpu_wait"))
        .expect("high gpu_wait json");
    assert_eq!(high_wait["session"].as_str(), Some("high"));
    wait_until_some(
        Duration::from_secs(10),
        Duration::from_millis(20),
        "two live tickets queued",
        || {
            let live = fs::read_dir(&prio_queue)
                .ok()?
                .flatten()
                .filter(|e| e.file_name().to_string_lossy().ends_with(".ticket"))
                .count();
            (live >= 2).then_some(())
        },
    )
    .expect("both waiters queued");
    drop(guard2);
    let low_status = wait_child(&mut low.child, 10, "low exits");
    let high_status = wait_child(&mut high.child, 10, "high exits");
    assert_eq!(low_status.code(), Some(0));
    assert_eq!(high_status.code(), Some(0));
    let order = read_text(&sb.path("order.txt"));
    assert_eq!(order, "high\nlow\n", "P-BB-20-12: priority admission order wrong");
    let low_out = stderr_json_lines(&read_text(&low.stderr));
    let high_out = stderr_json_lines(&read_text(&high.stderr));
    assert!(
        low_out
            .iter()
            .any(|v| v["stage"].as_str() == Some("running") && v["slot"].as_u64() == Some(1))
    );
    assert!(
        high_out
            .iter()
            .any(|v| v["stage"].as_str() == Some("running") && v["slot"].as_u64() == Some(1))
    );
    assert!(!is_flock_held(&guard2_path));
    assert!(!dead_ticket.exists());
}

/// P-BB-20-13: ba gpu status read-only accuracy for holders, elapsed time, and
/// priority/FIFO ticket queue (excluding dead unlocked tickets), plus offline
/// absent/evicted ba status and explicit missing-session NOT_FOUND.
#[test]
fn p_bb_20_13_gpu_status_and_offline_status() {
    let sb = Sandbox::new("t20-gpu-status").expect("sandbox");
    let mut iteration = 0u32;
    bb_property(
        "P-BB-20-13",
        4,
        gens::tuple((
            gens::i32_range(-2..=2),
            gens::i32_range(-2..=2),
            gens::i32_range(-2..=2),
            gens::u32_range(1..=9),
        )),
        |_cx, (p0, p1, p2, seq_base)| {
            let idx = iteration;
            iteration += 1;
            let prefix = sb.path(format!("gpu-prop-{idx}"));
            let prefix_s = prefix.to_string_lossy().into_owned();
            let queue_dir = PathBuf::from(format!("{}-queue", prefix.display()));
            let pid = std::process::id();
            let since = now_secs().saturating_sub(6);
            let priorities = [p0, p0, p1, p2];
            let base = u64::from(seq_base) * 10;

            // Take the three slots first: queueing locked tickets ahead of a later
            // acquire_gpu_slot would block it forever (4 locked tickets > 3 slots).
            let g1 = acquire_gpu_slot(&prefix, 3).expect("slot1 guard");
            let g2 = acquire_gpu_slot(&prefix, 3).expect("slot2 guard");
            let slot3 = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(format!("{}-3.lock", prefix.display()))
                .expect("slot3 file");
            flock_exclusive(&slot3).expect("lock slot3");
            let record = json!({
                "session": "daemon-x",
                "pid": pid,
                "since": now_secs().saturating_sub(10),
            });
            let mut writer = &slot3;
            writer
                .write_all(record.to_string().as_bytes())
                .expect("write slot3 holder");

            let mut held = Vec::new();
            let mut expected: Vec<(String, i32, u64)> = Vec::new();
            for (i, &prio) in priorities.iter().enumerate() {
                let seq = base + i as u64;
                let session = format!("t{i}-p{prio}-q{seq}");
                let (file, _name) = hold_ticket(&queue_dir, prio, seq, &session, pid, since);
                expected.push((session, prio, seq));
                held.push(file);
            }
            // Dead ticket is filed after slot acquisition (the admission scan removes dead
            // tickets), so the read-only status view is the thing that proves it stays.
            let dead = queue_dir.join("100-000000000999999999.ticket");
            fs::write(&dead, b"{}").expect("write dead ticket");

            let out = sb
                .ba_env(
                    &["gpu", "status"],
                    &[("BAKU_GPU_SLOTS", Some("3")), ("BAKU_GPU_SLOT_PREFIX", Some(prefix_s.as_str()))],
                )
                .expect("gpu status");
            prop_assert!(out.success(), "P-BB-20-13: gpu status failed: {}", out.summary());
            let status = out.json().expect("gpu status json");
            let slots = status["slots"].as_array().expect("slots array");
            prop_assert_eq!(slots.len(), 3);
            prop_assert_eq!(slots[0]["slot"].as_u64(), Some(1));
            prop_assert_eq!(slots[0]["taken"].as_bool(), Some(true));
            prop_assert_eq!(slots[0]["holder"]["pid"].as_u64(), Some(u64::from(pid)));
            prop_assert!(slots[0]["holder"]["session"].is_null());
            prop_assert_eq!(slots[1]["taken"].as_bool(), Some(true));
            prop_assert_eq!(slots[1]["holder"]["pid"].as_u64(), Some(u64::from(pid)));
            prop_assert_eq!(slots[2]["taken"].as_bool(), Some(true));
            prop_assert_eq!(slots[2]["holder"]["session"].as_str(), Some("daemon-x"));
            prop_assert_eq!(slots[2]["holder"]["pid"].as_u64(), Some(u64::from(pid)));
            prop_assert!(
                slots[2]["holder"]["elapsed_s"].as_u64().is_some_and(|s| s >= 5),
                "P-BB-20-13: holder elapsed_s missing or small: {}",
                slots[2]["holder"]
            );

            expected.sort_by_key(|(_, prio, seq)| (100 - (*prio).clamp(-100, 100), *seq));
            let queue = status["queue"].as_array().expect("queue array");
            prop_assert_eq!(queue.len(), expected.len(), "P-BB-20-13: dead ticket counted");
            for (slot, (session, _, _)) in queue.iter().zip(expected.iter()) {
                prop_assert_eq!(slot["session"].as_str(), Some(session.as_str()));
                prop_assert_eq!(slot["pid"].as_u64(), Some(u64::from(pid)));
                prop_assert!(
                    slot["elapsed_s"].as_u64().is_some_and(|s| s >= 3),
                    "P-BB-20-13: ticket elapsed_s wrong: {slot}"
                );
            }
            // Read-only: dead ticket stays, locks stay held, status is repeatable.
            prop_assert!(dead.exists());
            prop_assert!(is_flock_held(&g1.path));
            prop_assert!(is_flock_held(&g2.path));
            let out2 = sb
                .ba_env(
                    &["gpu", "status"],
                    &[("BAKU_GPU_SLOTS", Some("3")), ("BAKU_GPU_SLOT_PREFIX", Some(prefix_s.as_str()))],
                )
                .expect("gpu status repeat");
            let status2 = out2.json().expect("gpu status json 2");
            prop_assert_eq!(&status2["slots"], &status["slots"]);
            prop_assert_eq!(&status2["queue"], &status["queue"]);
            prop_assert!(dead.exists());
            drop(held);
            drop(g2);
            drop(g1);
            drop(slot3);
        },
    )
    .check();

    // Offline absent/evicted ba status must be read-only and never spawn a daemon.
    let offline = Sandbox::new("t20-offline").expect("offline sandbox");
    let absent = offline.ba(&["status"]).expect("absent status");
    absent.assert_ok("P-BB-20-13");
    let absent_json = absent.json().expect("absent json");
    assert_eq!(absent_json["session_id"].as_str(), Some("default"));
    assert_eq!(absent_json["state"].as_str(), Some("absent"));
    assert_eq!(absent_json["running"].as_bool(), Some(false));
    assert!(absent_json["note"].as_str().is_some_and(|s| !s.is_empty()));
    assert_eq!(absent_json["engine"].as_str(), Some("ba-daemon"));
    assert!(absent_json["build"]["commit"].as_str().is_some());
    assert!(absent_json["build"]["version"].as_str().is_some());
    assert!(!life_lock_path(&offline.runtime_dir, "default").exists());

    let logical_default = offline.runtime_dir.join("sessions").join("logical").join("default");
    fs::create_dir_all(&logical_default).expect("logical dir");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&logical_default, fs::Permissions::from_mode(0o700)).expect("chmod dir");
    }
    let expired_path = logical_default.join("expired.json");
    let expired_bytes = br#"{"reason":"retention expired","generation":1,"at":1}"#.to_vec();
    fs::write(&expired_path, &expired_bytes).expect("write expired.json");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&expired_path, fs::Permissions::from_mode(0o600)).expect("chmod file");
    }
    let evicted = offline.ba(&["status"]).expect("evicted status");
    evicted.assert_ok("P-BB-20-13");
    let evicted_json = evicted.json().expect("evicted json");
    assert_eq!(evicted_json["state"].as_str(), Some("evicted"));
    assert_eq!(evicted_json["running"].as_bool(), Some(false));
    let note = evicted_json["note"].as_str().expect("note");
    assert!(note.contains("evicted") && note.contains("retention expired"));
    assert_eq!(evicted_json["warnings"], json!([note]));
    assert_eq!(fs::read(&expired_path).expect("read expired"), expired_bytes);
    assert!(!life_lock_path(&offline.runtime_dir, "default").exists());

    // Explicit nonexistent session is NOT_FOUND and starts nothing.
    let missing = offline
        .ba(&["--session", "does-not-exist", "status"])
        .expect("missing status");
    missing.assert_exit("P-BB-20-13", 3);
    assert_eq!(missing.err_code().as_deref(), Some("NOT_FOUND"));
    assert!(!life_lock_path(&offline.runtime_dir, "does-not-exist").exists());
    assert!(!offline.runtime_dir.join("sessions/logical/does-not-exist").exists());
    let no_job = offline
        .ba(&["--session", "does-not-exist", "--no-start", "job.list"])
        .expect("offline job.list");
    no_job.assert_exit("P-BB-20-13", 3);
    assert_eq!(no_job.err_code().as_deref(), Some("NOT_FOUND"));

    // Offline status with tasks enabled merges the GPU slot/queue summary.
    let cfg_dir = offline.config_home.join("baku");
    let cfg_path = cfg_dir.join("config.json");
    fs::write(&cfg_path, r#"{"tasks":true,"gpu_slots":2}"#).expect("write config");
    let cfg_s = cfg_path.to_string_lossy().into_owned();
    let prefix = offline.path("status-gpu-prefix");
    let prefix_s = prefix.to_string_lossy().into_owned();
    let slot1 = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(format!("{}-1.lock", prefix.display()))
        .expect("slot1 lock");
    flock_exclusive(&slot1).expect("flock slot1");
    let holder_record = json!({
        "session": "worker-sess",
        "pid": std::process::id(),
        "since": now_secs().saturating_sub(12),
    });
    let mut writer = &slot1;
    writer
        .write_all(holder_record.to_string().as_bytes())
        .expect("write holder");
    let queue_dir = PathBuf::from(format!("{}-queue", prefix.display()));
    fs::create_dir_all(&queue_dir).expect("status queue dir");
    fs::write(queue_dir.join("100-00000000000000000001.ticket"), b"").expect("ticket1");
    fs::write(queue_dir.join("101-00000000000000000002.ticket"), b"").expect("ticket2");
    let summary = offline
        .ba_env(
            &["status"],
            &[
                ("BAKU_TASKS", None),
                ("BAKU_CONFIG", Some(cfg_s.as_str())),
                ("BAKU_GPU_SLOTS", Some("2")),
                ("BAKU_GPU_SLOT_PREFIX", Some(prefix_s.as_str())),
            ],
        )
        .expect("summary status");
    summary.assert_ok("P-BB-20-13");
    let summary_json = summary.json().expect("summary json");
    assert_eq!(summary_json["state"].as_str(), Some("evicted"));
    let gpu_slots = summary_json["gpu"]["slots"].as_array().expect("gpu slots");
    assert_eq!(gpu_slots.len(), 2);
    let slot_line = gpu_slots[0].as_str().expect("slot line");
    let held_s = parse_held_seconds(slot_line).unwrap_or_else(|| panic!("slot line format: {slot_line}"));
    assert!(held_s >= 8, "P-BB-20-13: held seconds too small: {slot_line}");
    assert_eq!(gpu_slots[1].as_str(), Some("slot 2: free"));
    assert_eq!(summary_json["gpu"]["queued"].as_u64(), Some(2));
    assert!(!life_lock_path(&offline.runtime_dir, "default").exists());
    drop(slot1);
}

/// P-BB-20-14: GPU policy object on a GPU-free daemon and init_gpu refusal.
#[test]
fn p_bb_20_14_gpu_policy_and_lazy_refusal() {
    let mut rig = Rig::direct(
        "t20-gpu-policy",
        "pol",
        None,
        &[("BAKU_GPU_DEVICE_PROBE", "present")],
    );
    let mut client = rig.client();
    let info = client
        .call("session.info", json!({}))
        .expect("session.info")
        .expect_ok("P-BB-20-14")
        .expect("session.info ok");
    let gpu = &info["gpu"];
    assert_eq!(gpu["enabled"].as_bool(), Some(false));
    assert_eq!(gpu["backend"].as_str(), Some("NONE"));
    assert_eq!(gpu["cycles_device"].as_str(), Some("CPU"));
    assert!(gpu["reason"].as_str().is_some_and(|s| !s.is_empty()));
    let ping = client
        .call("session.ping", json!({}))
        .expect("ping")
        .expect_ok("P-BB-20-14")
        .expect("ping ok");
    assert_eq!(ping["pong"].as_bool(), Some(true));
    assert_eq!(ping["gpu"]["enabled"].as_bool(), Some(false));
    assert_eq!(ping["gpu"]["backend"].as_str(), Some("NONE"));
    let refusal = client
        .err(
            "P-BB-20-14",
            "session.ping",
            json!({ "init_gpu": true }),
            ErrorCode::InvalidState,
        )
        .expect("init_gpu refused without GPU");
    assert!(refusal.message.contains("gpu = false"), "{}", refusal.message);
    assert!(refusal.fix_hint.is_some_and(|h| !h.is_empty()));
    let job = submit_bg(
        &mut client,
        "P-BB-20-14",
        "daemon.selftest",
        json!({ "steps": 1, "step_ms": 0 }),
    );
    let id = job["job_id"].as_str().expect("job id").to_string();
    let done = wait_job(&mut client, "P-BB-20-14", &id);
    assert_eq!(done["state"].as_str(), Some("succeeded"));
    let ping2 = client
        .call("session.ping", json!({}))
        .expect("ping2")
        .expect_ok("P-BB-20-14")
        .expect("ping2 ok");
    assert_eq!(ping2["pong"].as_bool(), Some(true));
    rig.finish();
}
