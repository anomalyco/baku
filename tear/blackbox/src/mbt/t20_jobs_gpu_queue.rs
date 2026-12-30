//! M-BB-20-1: black-box model-based test for background job lifecycle, option
//! stripping, FIFO list views, waits, cancellation and terminal stickiness.
//! Planted bug `job_name_swapped` corrupts the job_name sent to the daemon.

use ba_tear_bb::{AppTest, Choice, Client, Ctx, Daemon, DaemonOpts, Sandbox, test};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::time::Duration;
use tear_host::{ErasedTest, Failure, TestInfo, g};

const BUG: &str = "job_name_swapped";
const P: &str = "M-BB-20-1";

pub fn tests() -> Vec<Box<dyn ErasedTest>> {
    if ba_tear_bb::gpu_enabled() {
        return Vec::new();
    }
    vec![test(JobsGpuQueueModel)]
}

struct JobsGpuQueueModel;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
enum Op {
    Submit {
        steps: u32,
        step_ms: u32,
        name: String,
    },
    SubmitBare {
        steps: u32,
    },
    WaitLast {
        timeout_ms: u32,
        stream_progress: bool,
    },
    CancelLast,
    StatusLast,
    List {
        limit: u32,
        filter: u32,
    },
    Drain,
}

#[derive(Clone, Debug, Serialize)]
struct JobModel {
    job_id: String,
    name: String,
    cmd: String,
    expected_state: Option<String>,
    cancel_requested: bool,
}

#[derive(Clone, Debug, Default, Serialize)]
struct Model {
    jobs: Vec<JobModel>,
}

struct JobsApp {
    daemon: Daemon,
    _sb: Sandbox,
    client: Client,
}

impl JobsApp {
    fn call_ok(&mut self, cmd: &str, params: Value) -> Result<Value, Failure> {
        let reply = self.client.call(cmd, params)?;
        reply.expect_ok(P)
    }

    fn submit(&mut self, params: Value, model: &mut Model, model_name: String) -> Result<Value, Failure> {
        let reply = self.call_ok("daemon.selftest", params)?;
        if reply["accepted"].as_bool() != Some(true) || reply["state"].as_str() != Some("queued") {
            return Err(Failure::assert(
                format!("{P}@submit"),
                format!("unexpected background submit reply: {reply}"),
            ));
        }
        let job_id = reply["job_id"]
            .as_str()
            .ok_or_else(|| Failure::assert(format!("{P}@id"), format!("missing job_id: {reply}")))?
            .to_string();
        model.jobs.push(JobModel {
            job_id: job_id.clone(),
            name: model_name,
            cmd: "daemon.selftest".to_string(),
            expected_state: None,
            cancel_requested: false,
        });
        Ok(json!({ "job_id": job_id }))
    }
}

fn validate_terminal(job: &JobModel, view: &Value) -> Result<(), Failure> {
    let state = view["state"].as_str().unwrap_or("");
    if view["job_id"].as_str() != Some(job.job_id.as_str()) {
        return Err(Failure::mismatch(
            format!("{P}@wait-id"),
            json!(job.job_id),
            view["job_id"].clone(),
        ));
    }
    if view["name"].as_str() != Some(job.name.as_str()) {
        return Err(Failure::mismatch(
            format!("{P}@name"),
            json!(job.name),
            view["name"].clone(),
        ));
    }
    let params = view["params"]
        .as_object()
        .ok_or_else(|| Failure::assert(format!("{P}@params"), format!("params not object: {view}")))?;
    if params.contains_key("background") || params.contains_key("job_name") {
        return Err(Failure::assert(
            format!("{P}@params"),
            format!("job-control keys leaked into params: {view}"),
        ));
    }
    match state {
        "succeeded" => {
            if view["progress"].as_f64() != Some(1.0) || !view["result"].is_object() || !view["error"].is_null() {
                return Err(Failure::assert(
                    format!("{P}@success"),
                    format!("succeeded record inconsistent: {view}"),
                ));
            }
        }
        "failed" => {
            if !view["result"].is_null()
                || view["error"]["code"].as_str().is_none_or(str::is_empty)
                || view["error"]["message"].as_str().is_none_or(str::is_empty)
                || !view["progress"].as_f64().is_some_and(|v| v <= 0.99)
            {
                return Err(Failure::assert(
                    format!("{P}@failed"),
                    format!("failed record inconsistent: {view}"),
                ));
            }
        }
        "cancelled" => {
            if !view["result"].is_null()
                || view["error"]["code"].as_str() != Some("JOB_CANCELLED")
                || !view["progress"].as_f64().is_some_and(|v| v <= 0.99)
            {
                return Err(Failure::assert(
                    format!("{P}@cancelled"),
                    format!("cancelled record inconsistent: {view}"),
                ));
            }
        }
        other => {
            return Err(Failure::assert(
                format!("{P}@terminal"),
                format!("validate_terminal called on state {other}: {view}"),
            ));
        }
    }
    if view["finished_at"].as_f64().is_none() {
        return Err(Failure::assert(
            format!("{P}@finished"),
            format!("terminal job missing finished_at: {view}"),
        ));
    }
    Ok(())
}

impl AppTest for JobsGpuQueueModel {
    type App = JobsApp;
    type Action = Op;
    type Reply = Value;
    type State = Model;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "bb_t20_jobs_gpu_queue".to_string(),
            description: Some(
                "Background job submit/list/status/wait/cancel/stream state machine on a real daemon"
                    .to_string(),
            ),
            max_steps: Some(12),
            bug: Some(BUG.to_string()),
            ..Default::default()
        }
    }

    fn open(&self, _ctx: &mut Ctx<Model>) -> Result<JobsApp, Failure> {
        let sb = Sandbox::new("mbt-t20")
            .map_err(|e| Failure::assert(format!("{P}@open"), format!("sandbox: {e:#}")))?;
        let daemon = Daemon::start_in(&sb, DaemonOpts::direct("mbt20"))
            .map_err(|e| Failure::assert(format!("{P}@open"), format!("daemon: {e}")))?;
        let client = daemon.client()?;
        Ok(JobsApp {
            daemon,
            _sb: sb,
            client,
        })
    }

    fn choices(&self, _app: &JobsApp, _ctx: &Ctx<Model>) -> Vec<Choice<Op>> {
        vec![
            Choice::generated(
                "Submit",
                g::object([
                    ("op", g::constant("Submit")),
                    ("steps", g::int(1, 4)),
                    ("step_ms", g::int(0, 20)),
                    ("name", g::alphanumeric().min_len(1).max_len(6)),
                ]),
            )
            .weight(6),
            Choice::generated(
                "SubmitBare",
                g::object([
                    ("op", g::constant("SubmitBare")),
                    ("steps", g::int(1, 3)),
                ]),
            )
            .weight(1),
            Choice::generated(
                "WaitLast",
                g::object([
                    ("op", g::constant("WaitLast")),
                    ("timeout_ms", g::int(0, 60)),
                    ("stream_progress", g::boolean()),
                ]),
            )
            .weight(4),
            Choice::exact(Op::CancelLast).weight(4),
            Choice::exact(Op::StatusLast).weight(4),
            Choice::generated(
                "List",
                g::object([
                    ("op", g::constant("List")),
                    ("limit", g::int(1, 8)),
                    ("filter", g::int(0, 5)),
                ]),
            )
            .weight(4),
            Choice::exact(Op::Drain).weight(3),
        ]
    }

    fn act(&self, app: &mut JobsApp, action: Op, ctx: &mut Ctx<Model>) -> Result<Value, Failure> {
        match action {
            Op::Submit {
                steps,
                step_ms,
                name,
            } => {
                let sent_name = if ctx.bug(BUG) {
                    format!("{name}swap")
                } else {
                    name.clone()
                };
                let params = json!({
                    "steps": steps,
                    "step_ms": step_ms,
                    "background": true,
                    "job_name": sent_name,
                });
                app.submit(params, &mut ctx.state, name)
            }
            Op::SubmitBare { steps } => {
                let mut params = json!({
                    "steps": steps,
                    "step_ms": 0,
                    "background": true,
                });
                if ctx.bug(BUG) {
                    params["job_name"] = json!("swapped-bare");
                }
                app.submit(params, &mut ctx.state, "daemon.selftest".to_string())
            }
            Op::WaitLast {
                timeout_ms,
                stream_progress,
            } => {
                let Some(job) = ctx.state.jobs.last().cloned() else {
                    return Ok(json!({ "skipped": true }));
                };
                let view = app.call_ok(
                    "job.wait",
                    json!({
                        "job_id": job.job_id,
                        "timeout_ms": timeout_ms,
                        "stream_progress": stream_progress,
                    }),
                )?;
                let timed_out = view["timed_out"].as_bool().ok_or_else(|| {
                    Failure::assert(format!("{P}@wait"), format!("missing timed_out: {view}"))
                })?;
                let state = view["state"].as_str().unwrap_or("").to_string();
                if timed_out {
                    if !matches!(state.as_str(), "queued" | "running") {
                        return Err(Failure::assert(
                            format!("{P}@timeout"),
                            format!("timed_out on terminal state {state}: {view}"),
                        ));
                    }
                } else {
                    validate_terminal(&job, &view)?;
                    if let Some(model_job) = ctx.state.jobs.iter_mut().find(|j| j.job_id == job.job_id) {
                        model_job.expected_state = Some(state.clone());
                        if state == "cancelled" {
                            model_job.cancel_requested = true;
                        }
                    }
                }
                Ok(json!({ "state": state, "timed_out": timed_out }))
            }
            Op::CancelLast => {
                let Some(job) = ctx.state.jobs.last().cloned() else {
                    return Ok(json!({ "skipped": true }));
                };
                let reply = app.call_ok("job.cancel", json!({ "job_id": job.job_id }))?;
                if reply["job_id"].as_str() != Some(job.job_id.as_str()) {
                    return Err(Failure::mismatch(
                        format!("{P}@cancel-id"),
                        json!(job.job_id),
                        reply["job_id"].clone(),
                    ));
                }
                let cancelled = reply["cancelled"].as_bool().ok_or_else(|| {
                    Failure::assert(format!("{P}@cancel"), format!("missing cancelled: {reply}"))
                })?;
                let state = reply["state"].as_str().unwrap_or("").to_string();
                let model_job = ctx
                    .state
                    .jobs
                    .iter_mut()
                    .find(|j| j.job_id == job.job_id)
                    .ok_or_else(|| Failure::assert(format!("{P}@cancel"), "job vanished from model"))?;
                if cancelled {
                    match state.as_str() {
                        "cancelled" => {
                            model_job.expected_state = Some("cancelled".to_string());
                            model_job.cancel_requested = true;
                        }
                        "running" => model_job.cancel_requested = true,
                        other => {
                            return Err(Failure::assert(
                                format!("{P}@cancel"),
                                format!("cancelled=true on state {other}: {reply}"),
                            ));
                        }
                    }
                } else {
                    if !matches!(state.as_str(), "succeeded" | "failed" | "cancelled") {
                        return Err(Failure::assert(
                            format!("{P}@cancel"),
                            format!("cancelled=false on nonterminal state {state}: {reply}"),
                        ));
                    }
                    model_job.expected_state = Some(state.clone());
                }
                Ok(json!({ "cancelled": cancelled, "state": state }))
            }
            Op::StatusLast => {
                let Some(job) = ctx.state.jobs.last().cloned() else {
                    return Ok(json!({ "skipped": true }));
                };
                let view = app.call_ok("job.status", json!({ "job_id": job.job_id }))?;
                if view["job_id"].as_str() != Some(job.job_id.as_str()) {
                    return Err(Failure::mismatch(
                        format!("{P}@status-id"),
                        json!(job.job_id),
                        view["job_id"].clone(),
                    ));
                }
                if view["name"].as_str() != Some(job.name.as_str()) {
                    return Err(Failure::mismatch(
                        format!("{P}@name"),
                        json!(job.name),
                        view["name"].clone(),
                    ));
                }
                let params = view["params"].as_object().ok_or_else(|| {
                    Failure::assert(format!("{P}@params"), format!("status params missing: {view}"))
                })?;
                if params.contains_key("background") || params.contains_key("job_name") {
                    return Err(Failure::assert(
                        format!("{P}@params"),
                        format!("job-control keys leaked in status: {view}"),
                    ));
                }
                let state = view["state"].as_str().unwrap_or("");
                if let Some(expected) = &job.expected_state
                    && state != expected.as_str()
                {
                    return Err(Failure::mismatch(
                        format!("{P}@state"),
                        json!(expected),
                        view["state"].clone(),
                    ));
                }
                if job.cancel_requested && view["cancel_requested"].as_bool() != Some(true) {
                    return Err(Failure::mismatch(
                        format!("{P}@cancel_requested"),
                        json!(true),
                        view["cancel_requested"].clone(),
                    ));
                }
                Ok(json!({ "state": state }))
            }
            Op::List { limit, filter } => {
                let state_filter = match filter {
                    0 => Some("queued"),
                    1 => Some("running"),
                    2 => Some("succeeded"),
                    3 => Some("cancelled"),
                    4 => Some("failed"),
                    _ => Some("succeeded"),
                };
                let params = json!({ "limit": limit, "state": state_filter });
                let list = app.call_ok("job.list", params)?;
                let rows = list["jobs"].as_array().ok_or_else(|| {
                    Failure::assert(format!("{P}@list"), format!("jobs not array: {list}"))
                })?;
                if rows.len() > limit as usize {
                    return Err(Failure::assert(
                        format!("{P}@limit"),
                        format!("job.list returned {} rows for limit {limit}", rows.len()),
                    ));
                }
                if list["count"].as_u64() != Some(rows.len() as u64) {
                    return Err(Failure::mismatch(
                        format!("{P}@count"),
                        json!(rows.len()),
                        list["count"].clone(),
                    ));
                }
                if list["matched"].as_u64().is_none_or(|m| m < rows.len() as u64) {
                    return Err(Failure::assert(
                        format!("{P}@matched"),
                        format!("matched smaller than count: {list}"),
                    ));
                }
                if list["total"].as_u64() != Some(ctx.state.jobs.len() as u64) {
                    return Err(Failure::mismatch(
                        format!("{P}@total"),
                        json!(ctx.state.jobs.len()),
                        list["total"].clone(),
                    ));
                }
                if list["backend"].as_str() != Some("ba-daemon") {
                    return Err(Failure::mismatch(
                        format!("{P}@backend"),
                        json!("ba-daemon"),
                        list["backend"].clone(),
                    ));
                }
                let row_ids: Vec<&str> = rows.iter().filter_map(|r| r["job_id"].as_str()).collect();
                let ordered: Vec<&str> = ctx
                    .state
                    .jobs
                    .iter()
                    .rev()
                    .map(|j| j.job_id.as_str())
                    .filter(|id| row_ids.contains(id))
                    .collect();
                if row_ids != ordered {
                    return Err(Failure::mismatch(
                        format!("{P}@order"),
                        json!(ordered),
                        json!(row_ids),
                    ));
                }
                let wanted = state_filter.unwrap_or("");
                for row in rows {
                    let id = row["job_id"].as_str().unwrap_or("");
                    let Some(model_job) = ctx.state.jobs.iter().find(|j| j.job_id == id) else {
                        return Err(Failure::assert(
                            format!("{P}@list-unknown"),
                            format!("list returned unknown job: {row}"),
                        ));
                    };
                    if row["name"].as_str() != Some(model_job.name.as_str()) {
                        return Err(Failure::mismatch(
                            format!("{P}@name"),
                            json!(model_job.name),
                            row["name"].clone(),
                        ));
                    }
                    if row["state"].as_str() != Some(wanted) {
                        return Err(Failure::mismatch(
                            format!("{P}@filter"),
                            json!(wanted),
                            row["state"].clone(),
                        ));
                    }
                    if let Some(expected) = &model_job.expected_state
                        && row["state"].as_str() != Some(expected.as_str())
                    {
                        return Err(Failure::mismatch(
                            format!("{P}@state"),
                            json!(expected),
                            row["state"].clone(),
                        ));
                    }
                }
                Ok(json!({ "count": rows.len() }))
            }
            Op::Drain => {
                let jobs: Vec<JobModel> = ctx.state.jobs.clone();
                for job in jobs {
                    if job.expected_state.is_some() {
                        continue;
                    }
                    let view = app.call_ok("job.wait", json!({ "job_id": job.job_id }))?;
                    let state = view["state"].as_str().unwrap_or("").to_string();
                    validate_terminal(&job, &view)?;
                    if let Some(model_job) = ctx.state.jobs.iter_mut().find(|j| j.job_id == job.job_id) {
                        model_job.expected_state = Some(state.clone());
                        if state == "cancelled" {
                            model_job.cancel_requested = true;
                        }
                    }
                }
                Ok(json!("drained"))
            }
        }
    }

    fn check(&self, app: &JobsApp, ctx: &Ctx<Model>) -> Result<(), Failure> {
        let mut client = app.daemon.client()?;
        client.set_timeout(Duration::from_secs(10));
        let list = client
            .call("job.list", json!({ "limit": 1000 }))?
            .expect_ok(P)?;
        if list["total"].as_u64() != Some(ctx.state.jobs.len() as u64) {
            return Err(Failure::mismatch(
                format!("{P}@total"),
                json!(ctx.state.jobs.len()),
                list["total"].clone(),
            ));
        }
        let rows = list["jobs"]
            .as_array()
            .ok_or_else(|| Failure::assert(format!("{P}@list"), format!("jobs not array: {list}")))?;
        let observed: Vec<&str> = rows.iter().filter_map(|r| r["job_id"].as_str()).collect();
        let expected: Vec<&str> = ctx.state.jobs.iter().rev().map(|j| j.job_id.as_str()).collect();
        if observed != expected {
            return Err(Failure::mismatch(
                format!("{P}@order"),
                json!(expected),
                json!(observed),
            ));
        }
        for row in rows {
            let id = row["job_id"].as_str().unwrap_or("");
            let Some(model) = ctx.state.jobs.iter().find(|j| j.job_id == id) else {
                return Err(Failure::assert(
                    format!("{P}@unknown"),
                    format!("unknown job in list: {row}"),
                ));
            };
            if row["name"].as_str() != Some(model.name.as_str()) {
                return Err(Failure::mismatch(
                    format!("{P}@name"),
                    json!(model.name),
                    row["name"].clone(),
                ));
            }
            if row["cmd"].as_str() != Some(model.cmd.as_str()) {
                return Err(Failure::mismatch(
                    format!("{P}@cmd"),
                    json!(model.cmd),
                    row["cmd"].clone(),
                ));
            }
            let state = row["state"].as_str().unwrap_or("");
            if !matches!(state, "queued" | "running" | "succeeded" | "failed" | "cancelled") {
                return Err(Failure::assert(
                    format!("{P}@state"),
                    format!("invalid state {state}: {row}"),
                ));
            }
            if let Some(expected_state) = &model.expected_state
                && state != expected_state.as_str()
            {
                return Err(Failure::mismatch(
                    format!("{P}@state"),
                    json!(expected_state),
                    row["state"].clone(),
                ));
            }
            if model.cancel_requested && row["cancel_requested"].as_bool() != Some(true) {
                return Err(Failure::mismatch(
                    format!("{P}@cancel_requested"),
                    json!(true),
                    row["cancel_requested"].clone(),
                ));
            }
        }
        Ok(())
    }

    fn daemons<'a>(&self, app: &'a mut JobsApp) -> Vec<&'a mut Daemon> {
        vec![&mut app.daemon]
    }

    fn finish(&self, app: &mut JobsApp, ctx: &mut Ctx<Model>) -> Result<(), Failure> {
        let jobs: Vec<JobModel> = ctx.state.jobs.clone();
        for job in jobs {
            if job.expected_state.is_none() {
                let _ = app.client.call("job.wait", json!({ "job_id": job.job_id }));
            }
        }
        Ok(())
    }
}
