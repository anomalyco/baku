//! M-BB-26 cloud chaos-monkey model: seeded, shrinkable multi-fault state
//! machine over a real loopback cloud-provider stand-in and real ephemeral
//! render workers (zero real provider traffic, $0.00/hr).
//!
//! Drives cloud renders (warm and one-shot), capacity stockouts, HTTP 500/429
//! faults, dropped create replies, provider-pod kills, reconcile/down and
//! recovery with strict wire-contract, ledger, output-image, redaction and
//! zero-orphan invariants after every step. Under `--plant-bug` the mock leaks
//! a deleted pod while reporting it gone, and the real check() invariants catch
//! the orphan immediately.

use ba_tear_bb::locks::{pids_with_runtime_env, process_alive};
use ba_tear_bb::mock_http::{HttpAction, HttpRequest, HttpResponse, MockHttpServer};
use ba_tear_bb::oracles::read_image;
use ba_tear_bb::{
    AppTest, Bins, Choice, CmdOut, Ctx, Sandbox, SandboxOpts, cloud_mock_enabled, gpu_enabled,
    require_blood, require_cycles, test, wait_until,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tear_host::{ErasedTest, Failure, TestInfo, g};

const KEY: &str = "baku-mock-key";
const KEY_ENV: &str = "BAKU_MOCK_API_KEY";
const IMAGE: &str = "example.org/team/worker@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const SESSION: &str = "film";
const PROVIDER: &str = "lab";
const GPU_5090: &str = "NVIDIA GeForce RTX 5090";
const GPU_4090: &str = "NVIDIA GeForce RTX 4090";
const FOREIGN_ID: &str = "foreign-keep-001";
const FOREIGN_TAG: &str = "ba-foreign-000000000000-0000000000000000";
const FRAME_W: u32 = 64;
const FRAME_H: u32 = 36;
const MAX_INSTANCES: usize = 2;
const BUG: &str = "cloud-chaos-orphan-pod-leak";
const PROP: &str = "M-BB-26";

const SCENE_BLOOD: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    s.sky(0.08, 0.12, 0.18)?
    let mat = s.material("Mat", baku.pbr(0.8, 0.25, 0.2, 0.1, 0.4))?
    let _ = s.box("Cube", 1.2, 1.2, 1.2)?.at(0.0, 0.0, 0.6)?.mat(mat)?
    let _ = s.light(baku.area(160.0, 1.5).at(-2.0, -2.5, 3.0).look_at(0.0, 0.0, 0.6))?.hide_from_camera()?
    s.shot(baku.Shot {
        frame: 1u32,
        name: "Cam",
        camera: baku.camera(42.0).at(0.0, -4.5, 1.8).look_at(0.0, 0.0, 0.6),
    })?
    s.lint()?
}
"#;

pub fn tests() -> Vec<Box<dyn ErasedTest>> {
    if gpu_enabled() || !cloud_mock_enabled() {
        return Vec::new();
    }
    vec![test(CloudChaosMonkey)]
}

fn fail(tag: &str, message: impl Into<String>) -> Failure {
    Failure::assert(format!("{PROP}@{tag}"), message)
}

fn valid_tag(tag: &str) -> bool {
    let hex = |s: &str, n: usize| {
        s.len() == n && s.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f'))
    };
    tag.strip_prefix("ba-")
        .and_then(|s| s.split_once('-'))
        .is_some_and(|(a, b)| hex(a, 12) && hex(b, 16))
}

fn gpu_memory(gpu: &str) -> Option<u32> {
    match gpu {
        GPU_5090 => Some(32),
        GPU_4090 => Some(24),
        _ => None,
    }
}

fn gpu_price(gpu: &str) -> Option<f64> {
    match gpu {
        GPU_5090 => Some(0.89),
        GPU_4090 => Some(0.69),
        _ => None,
    }
}

fn provider_row(id: &str, tag: &str, gpu: &str, state: &str) -> Value {
    let cost = gpu_price(gpu).unwrap_or(0.89);
    json!({
        "id": id,
        "name": tag,
        "gpu": {"id": gpu, "count": 1},
        "cloud": "SECURE",
        "cost": cost,
        "status": state
    })
}

// ---------------------------------------------------------------------------
// Loopback provider stand-in with spawning ephemeral workers and fault injectors
// ---------------------------------------------------------------------------

struct Pod {
    sb: Sandbox,
    child: Child,
    pid: u32,
    killed: bool,
}

impl Pod {
    fn spawn(bins: &Bins, token: &str) -> Result<Self, String> {
        let sb = Sandbox::with_opts(
            "bb-chaos-pod",
            SandboxOpts {
                bins: Some(bins.clone()),
                timeout: Some(Duration::from_secs(30)),
                ..SandboxOpts::default()
            },
        )
        .map_err(|e| format!("{e:#}"))?;
        sb.write_farm_policy(&json!({"loopback": true, "device": "CPU"}))
            .map_err(|e| format!("{e:#}"))?;
        let log_path = sb.logs_dir.join("pod.log");
        let log = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)
            .map_err(|e| format!("{}: {e}", log_path.display()))?;
        let mut cmd = sb.ba_cmd();
        cmd.args(["worker", "join", "--token", "--ephemeral"])
            .env("BAKU_JOIN_TOKEN", token)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::from(log))
            .process_group(0);
        let child = cmd.spawn().map_err(|e| e.to_string())?;
        let pid = child.id();
        Ok(Self {
            sb,
            child,
            pid,
            killed: false,
        })
    }

    fn kill(&mut self) {
        if self.killed {
            return;
        }
        self.killed = true;
        if let Ok(pgid) = i32::try_from(self.pid)
            && pgid > 1
        {
            // SAFETY: this child leads its own process group and has not been reaped yet.
            unsafe {
                libc::killpg(pgid, libc::SIGCONT);
                libc::killpg(pgid, libc::SIGKILL);
            }
        }
        let _ = self.child.wait();
        self.sb.stop_all();
    }
}

impl Drop for Pod {
    fn drop(&mut self) {
        self.kill();
    }
}

#[derive(Clone, Debug)]
enum CreateFault {
    /// Reply/drop before committing any provider pod.
    BeforeCommit(HttpAction),
    /// Commit a real hidden pod, then execute the action (e.g. drop the reply).
    CommitHiddenThen(HttpAction),
}

#[derive(Clone, Debug)]
enum DeleteFault {
    /// Reply with the action while leaving the provider pod alive.
    KeepAlive(HttpAction),
}

struct Machine {
    id: String,
    tag: String,
    gpu: String,
    state: String,
    exists: bool,
    hidden: bool,
    leaked: bool,
    pod: Option<Pod>,
    pid: Option<u32>,
}

struct MockInner {
    bins: Bins,
    expected_host: String,
    machines: Vec<Machine>,
    foreign_alive: bool,
    stockout: BTreeMap<String, (u16, String)>,
    create_faults: VecDeque<CreateFault>,
    list_faults: VecDeque<HttpAction>,
    delete_faults: VecDeque<DeleteFault>,
    bug: bool,
    contract_errors: Vec<String>,
}

struct ChaosCloudMock {
    server: MockHttpServer,
    inner: Arc<Mutex<MockInner>>,
}

impl ChaosCloudMock {
    fn new(bins: Bins, bug: bool) -> Result<Self, String> {
        let inner = Arc::new(Mutex::new(MockInner {
            bins,
            expected_host: String::new(),
            machines: Vec::new(),
            foreign_alive: true,
            stockout: BTreeMap::new(),
            create_faults: VecDeque::new(),
            list_faults: VecDeque::new(),
            delete_faults: VecDeque::new(),
            bug,
            contract_errors: Vec::new(),
        }));
        let shared = Arc::clone(&inner);
        let server = MockHttpServer::start(move |req| match shared.lock() {
            Ok(mut guard) => guard.handle(req),
            Err(_) => HttpAction::Reply(HttpResponse::json(
                500,
                &json!({"detail": "poisoned mock state"}),
            )),
        })
        .map_err(|e| format!("{e:#}"))?;
        let host = server.host_port();
        if let Ok(mut guard) = inner.lock() {
            guard.expected_host = host;
        }
        Ok(Self { server, inner })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, MockInner> {
        self.inner.lock().unwrap_or_else(|err| err.into_inner())
    }

    fn host_port(&self) -> String {
        self.server.host_port()
    }

    fn contract_errors(&self) -> Vec<String> {
        self.lock().contract_errors.clone()
    }

    fn foreign_alive(&self) -> bool {
        self.lock().foreign_alive
    }

    fn active_owned_pods(&self) -> usize {
        self.lock().machines.iter().filter(|m| m.exists).count()
    }

    fn hidden_count(&self) -> usize {
        self.lock()
            .machines
            .iter()
            .filter(|m| m.exists && m.hidden)
            .count()
    }

    fn all_recorded_pids_dead(&self) -> bool {
        self.lock()
            .machines
            .iter()
            .filter_map(|m| m.pid)
            .all(|pid| !process_alive(pid))
    }

    fn cleanup_faults_pending(&self) -> usize {
        let inner = self.lock();
        inner.list_faults.len() + inner.delete_faults.len()
    }

    fn create_faults_pending(&self) -> usize {
        self.lock().create_faults.len()
    }

    fn both_stocked_out(&self) -> bool {
        let inner = self.lock();
        inner.stockout.contains_key(GPU_5090) && inner.stockout.contains_key(GPU_4090)
    }

    fn stockout_gpu(&self, gpu: &str, code: u16, detail: &str) {
        self.lock()
            .stockout
            .insert(gpu.to_owned(), (code, detail.to_owned()));
    }

    fn clear_stockout(&self, gpu: &str) {
        self.lock().stockout.remove(gpu);
    }

    fn clear_stockouts(&self) {
        self.lock().stockout.clear();
    }

    fn arm_create_fault(&self, fault: CreateFault) {
        self.lock().create_faults.push_back(fault);
    }

    fn arm_delete_fault(&self, fault: DeleteFault) {
        self.lock().delete_faults.push_back(fault);
    }

    fn arm_list_fault(&self, action: HttpAction) {
        self.lock().list_faults.push_back(action);
    }

    fn publish_hidden(&self) {
        let mut inner = self.lock();
        for machine in &mut inner.machines {
            machine.hidden = false;
        }
    }

    fn kill_active_pod(&self) -> Option<String> {
        let mut inner = self.lock();
        let idx = inner
            .machines
            .iter()
            .position(|m| m.exists && !m.leaked && !m.hidden && m.state != "TERMINATED")
            .or_else(|| {
                inner
                    .machines
                    .iter()
                    .position(|m| m.exists && !m.leaked && m.state != "TERMINATED")
            })?;
        let machine = &mut inner.machines[idx];
        let id = machine.id.clone();
        if let Some(mut pod) = machine.pod.take() {
            pod.kill();
        }
        machine.state = "EXITED".to_owned();
        Some(id)
    }

    fn clear_all_faults(&self) {
        let mut inner = self.lock();
        inner.stockout.clear();
        inner.create_faults.clear();
        inner.list_faults.clear();
        inner.delete_faults.clear();
    }
}

impl Drop for ChaosCloudMock {
    fn drop(&mut self) {
        if let Ok(mut inner) = self.inner.lock() {
            for machine in &mut inner.machines {
                if let Some(mut pod) = machine.pod.take() {
                    pod.kill();
                }
            }
        }
    }
}

impl MockInner {
    fn reject(&mut self, message: String) -> HttpAction {
        self.contract_errors.push(message.clone());
        HttpAction::Reply(HttpResponse::json(400, &json!({"detail": message})))
    }

    fn validate_headers(&self, req: &HttpRequest) -> Result<(), String> {
        if req.header("host") != Some(self.expected_host.as_str()) {
            return Err("unexpected Host header".into());
        }
        if !req
            .header("accept")
            .is_some_and(|v| v.contains("application/json"))
        {
            return Err("missing Accept application/json".into());
        }
        let expected = format!("Bearer {KEY}");
        if req.header("authorization") != Some(expected.as_str()) {
            return Err("wrong Authorization header".into());
        }
        if req.method == "POST" && req.body.is_empty() && req.header("content-length") != Some("0")
        {
            return Err("POST without body requires Content-Length: 0".into());
        }
        if req.method == "POST"
            && !req.body.is_empty()
            && !req
                .header("content-type")
                .is_some_and(|v| v.starts_with("application/json"))
        {
            return Err("POST body requires Content-Type application/json".into());
        }
        if req.body.windows(KEY.len()).any(|w| w == KEY.as_bytes()) {
            return Err("credential in request body".into());
        }
        Ok(())
    }

    fn commit_machine(
        &mut self,
        tag: &str,
        token: &str,
        gpu: &str,
        hidden: bool,
    ) -> Result<(String, Value), String> {
        let pod = Pod::spawn(&self.bins, token)?;
        let pid = pod.pid;
        let id = format!("mockpod{:07}", self.machines.len() + 1);
        let state = "RUNNING".to_owned();
        let reply = provider_row(&id, tag, gpu, &state);
        self.machines.push(Machine {
            id: id.clone(),
            tag: tag.to_owned(),
            gpu: gpu.to_owned(),
            state,
            exists: true,
            hidden,
            leaked: false,
            pod: Some(pod),
            pid: Some(pid),
        });
        Ok((id, reply))
    }

    fn handle_quote(&mut self, target: &str) -> HttpAction {
        let encoded = target.strip_prefix("/v2/catalog/gpus/").unwrap_or("");
        let gpu = encoded.split('?').next().unwrap_or("").replace("%20", " ");
        let (Some(memory), Some(price)) = (gpu_memory(gpu.as_str()), gpu_price(gpu.as_str()))
        else {
            return self.reject(format!("unexpected quote sku {gpu}"));
        };
        HttpAction::Reply(HttpResponse::json(
            200,
            &json!({
                "id": gpu,
                "memory": memory,
                "secure": true,
                "price": {"secure": price}
            }),
        ))
    }

    fn handle_create(&mut self, req: &HttpRequest) -> HttpAction {
        let Ok(body) = req.json() else {
            return self.reject("invalid create JSON".into());
        };
        let Some(tag) = body.pointer("/name").and_then(Value::as_str) else {
            return self.reject("missing create tag".into());
        };
        let Some(token) = body.pointer("/env/BAKU_JOIN_TOKEN").and_then(Value::as_str) else {
            return self.reject("missing create token".into());
        };
        let Some(gpu) = body.pointer("/gpu/id").and_then(Value::as_str) else {
            return self.reject("missing create gpu".into());
        };
        if !valid_tag(tag)
            || !token.starts_with("bkt1_")
            || token.len() > 8192
            || gpu_price(gpu).is_none()
        {
            return self.reject("invalid create identity".into());
        }
        let expected = json!({
            "name": tag,
            "image": IMAGE,
            "env": {"BAKU_JOIN_TOKEN": token},
            "gpu": {"id": gpu, "count": 1},
            "cloud": "SECURE",
            "disk": 50,
            "ports": [],
            "restarts": {"policy": "NEVER", "terminateOnExit": true}
        });
        if body != expected {
            return self.reject("create payload does not match provider contract".into());
        }
        if let Some(fault) = self.create_faults.pop_front() {
            return match fault {
                CreateFault::BeforeCommit(action) => action,
                CreateFault::CommitHiddenThen(action) => {
                    if let Err(err) = self.commit_machine(tag, token, gpu, true) {
                        return self.reject(format!("pod spawn failed: {err}"));
                    }
                    action
                }
            };
        }
        let stockout = self.stockout.get(gpu).cloned();
        if let Some((code, detail)) = stockout {
            return HttpAction::Reply(HttpResponse::json(code, &json!({"detail": detail})));
        }
        match self.commit_machine(tag, token, gpu, false) {
            Ok((_, reply)) => HttpAction::Reply(HttpResponse::json(200, &reply)),
            Err(err) => self.reject(format!("pod spawn failed: {err}")),
        }
    }

    fn handle_list(&mut self) -> HttpAction {
        if let Some(fault) = self.list_faults.pop_front() {
            return fault;
        }
        let mut rows = Vec::new();
        if self.foreign_alive {
            rows.push(provider_row(FOREIGN_ID, FOREIGN_TAG, GPU_5090, "RUNNING"));
        }
        for machine in &self.machines {
            if machine.exists && !machine.hidden && !machine.leaked {
                rows.push(provider_row(
                    machine.id.as_str(),
                    machine.tag.as_str(),
                    machine.gpu.as_str(),
                    machine.state.as_str(),
                ));
            }
        }
        HttpAction::Reply(HttpResponse::json(
            200,
            &json!({"pods": rows, "pagination": {"hasNextPage": false, "nextCursor": null}}),
        ))
    }

    fn handle_status(&mut self, id: &str) -> HttpAction {
        if id == FOREIGN_ID {
            return self.reject(format!("status requested for foreign pod {id}"));
        }
        let found = self
            .machines
            .iter()
            .find(|m| m.id == id && m.exists && !m.hidden && !m.leaked)
            .map(|m| (m.id.clone(), m.tag.clone(), m.gpu.clone(), m.state.clone()));
        match found {
            Some((mid, tag, gpu, state)) => HttpAction::Reply(HttpResponse::json(
                200,
                &provider_row(&mid, &tag, &gpu, &state),
            )),
            None => HttpAction::Reply(HttpResponse::json(404, &Value::Null)),
        }
    }

    fn handle_delete(&mut self, id: &str) -> HttpAction {
        if id == FOREIGN_ID {
            self.foreign_alive = false;
            return self.reject(format!("DELETE requested for foreign pod {id}"));
        }
        if let Some(fault) = self.delete_faults.pop_front() {
            return match fault {
                DeleteFault::KeepAlive(action) => action,
            };
        }
        let Some(idx) = self.machines.iter().position(|m| m.id == id) else {
            return HttpAction::Reply(HttpResponse::json(404, &Value::Null));
        };
        if !self.machines[idx].exists || self.machines[idx].leaked {
            return HttpAction::Reply(HttpResponse::empty(204));
        }
        let bug = self.bug;
        let machine = &mut self.machines[idx];
        if let Some(mut pod) = machine.pod.take() {
            pod.kill();
        }
        machine.state = "TERMINATED".to_owned();
        if bug {
            machine.leaked = true;
        } else {
            machine.exists = false;
        }
        HttpAction::Reply(HttpResponse::empty(204))
    }

    fn handle(&mut self, req: &HttpRequest) -> HttpAction {
        if let Err(message) = self.validate_headers(req) {
            return self.reject(message);
        }
        if req.method == "GET" && req.target.starts_with("/v2/catalog/gpus/") {
            return self.handle_quote(&req.target);
        }
        if req.method == "GET" && req.target.starts_with("/v2/catalog/datacenters") {
            return HttpAction::Reply(HttpResponse::json(200, &json!({"dataCenters": []})));
        }
        if req.method == "GET" && (req.target == "/v2/pods" || req.target.starts_with("/v2/pods?"))
        {
            return self.handle_list();
        }
        if req.method == "POST" && req.target == "/v2/pods" {
            return self.handle_create(req);
        }
        if req.method == "GET"
            && let Some(id) = req.target.strip_prefix("/v2/pods/")
        {
            return self.handle_status(id);
        }
        if req.method == "DELETE"
            && let Some(id) = req.target.strip_prefix("/v2/pods/")
        {
            return self.handle_delete(id);
        }
        self.reject(format!("unexpected request {} {}", req.method, req.target))
    }
}

// ---------------------------------------------------------------------------
// Model state, ledger / output / redaction helpers
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default, Serialize)]
struct ModelState {
    spent_floor: u64,
    saw_ledger: bool,
    expect_zero_pods: bool,
    attempted_render: bool,
    render_count: u32,
    render_dirs: Vec<String>,
    secret_leaked: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
enum ChaosAction {
    CloudRender { keep_warm: bool, count: i32 },
    InjectCapacityOutage { sku: i32 },
    InjectHttp500 { target: i32 },
    KillCloudPod,
    DropCreateReply,
    Reconcile,
    FarmDown,
    ClearFaults,
}

struct ChaosApp {
    sb: Sandbox,
    mock: ChaosCloudMock,
    ledger_path: PathBuf,
    cloud_dir: PathBuf,
}

struct CloudChaosMonkey;

fn check_redaction(state: &mut ModelState, out: &CmdOut, label: &str) -> Result<(), Failure> {
    for text in [&out.stdout, &out.stderr] {
        if text.contains(KEY) || text.contains("bkt1_") {
            state.secret_leaked = true;
            return Err(fail(
                label,
                format!(
                    "credential or join token leaked in CLI output:\n{}",
                    out.summary()
                ),
            ));
        }
    }
    Ok(())
}

fn read_ledger_checked(path: &Path) -> Result<Option<Value>, String> {
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(format!("read ledger {}: {err}", path.display())),
    };
    if bytes.len() <= 32 {
        return Err("ledger file too short".into());
    }
    let (payload, stored) = bytes.split_at(bytes.len() - 32);
    let hash = blake3::Hasher::new_derive_key("Baku cloud farm ledger v1")
        .update(PROVIDER.as_bytes())
        .update(&[0])
        .update(payload)
        .finalize();
    if hash.as_bytes() != stored {
        return Err("ledger checksum mismatch".into());
    }
    let value: Value =
        serde_json::from_slice(payload).map_err(|err| format!("ledger JSON invalid: {err}"))?;
    if value.get("spent_micro").and_then(Value::as_u64).is_none() {
        return Err("ledger missing spent_micro".into());
    }
    if value.get("instances").and_then(Value::as_array).is_none() {
        return Err("ledger missing instances".into());
    }
    Ok(Some(value))
}

fn ledger_has_unconfirmed(path: &Path) -> Result<bool, Failure> {
    let ledger = read_ledger_checked(path).map_err(|e| fail("ledger", e))?;
    Ok(ledger.is_some_and(|value| {
        value["instances"].as_array().is_some_and(|rows| {
            rows.iter().any(|row| {
                row.get("id").is_none_or(|value| value.is_null())
                    || row.get("retiring").and_then(Value::as_bool) == Some(true)
            })
        })
    }))
}

fn sync_ledger(app: &ChaosApp, state: &mut ModelState) -> Result<(), Failure> {
    match read_ledger_checked(&app.ledger_path) {
        Ok(Some(ledger)) => {
            let spent = ledger["spent_micro"].as_u64().unwrap_or(0);
            if spent < state.spent_floor {
                return Err(fail(
                    "ledger-spent",
                    format!(
                        "spent_micro decreased from {} to {spent}",
                        state.spent_floor
                    ),
                ));
            }
            state.spent_floor = spent;
            state.saw_ledger = true;
            Ok(())
        }
        Ok(None) => {
            if state.saw_ledger {
                Err(fail("ledger-missing", "cloud ledger file disappeared"))
            } else {
                Ok(())
            }
        }
        Err(err) => Err(fail("ledger-invalid", err)),
    }
}

fn list_use_locks(dir: &Path) -> Vec<String> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out: Vec<String> = entries
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name().to_string_lossy().into_owned();
            name.ends_with(".use").then_some(name)
        })
        .collect();
    out.sort();
    out
}

fn validate_render_output(dir: &Path, label: &str) -> Result<(), Failure> {
    for frame in [1u32, 2] {
        let path = dir.join(format!("frame_{frame:04}.png"));
        let stats =
            read_image(&path).map_err(|e| fail(label, format!("{}: {e:#}", path.display())))?;
        if (stats.width, stats.height) != (FRAME_W, FRAME_H) {
            return Err(Failure::mismatch(
                format!("{PROP}@{label}"),
                [FRAME_W, FRAME_H],
                [stats.width, stats.height],
            ));
        }
        if stats.mean_luma <= 0.0 || stats.non_black_frac <= 0.0 {
            return Err(fail(
                label,
                format!(
                    "{} is blank (mean_luma={}, non_black_frac={})",
                    path.display(),
                    stats.mean_luma,
                    stats.non_black_frac
                ),
            ));
        }
    }
    Ok(())
}

fn validate_error_envelope(out: &CmdOut, label: &str) -> Result<(), Failure> {
    if out.success() {
        return Err(fail(label, "expected non-zero exit"));
    }
    if out.stderr.contains("panicked at ") || out.signal().is_some() {
        return Err(fail(label, format!("command crashed:\n{}", out.summary())));
    }
    let err = out
        .err_json()
        .map_err(|e| fail(label, format!("{e:#}\n{}", out.summary())))?;
    if err.get("ok").and_then(Value::as_bool) != Some(false) {
        return Err(fail(
            label,
            format!("error envelope ok is not false: {err}"),
        ));
    }
    let code = err
        .pointer("/error/code")
        .and_then(Value::as_str)
        .unwrap_or("");
    let message = err
        .pointer("/error/message")
        .and_then(Value::as_str)
        .unwrap_or("");
    if code.is_empty() || message.is_empty() {
        return Err(fail(
            label,
            format!("error envelope missing code/message: {err}"),
        ));
    }
    Ok(())
}

/// Poll a short local grace window without blocking the host thread.
fn wait_local_grace(duration: Duration) {
    let until = Instant::now() + duration;
    let _ = wait_until(
        duration + Duration::from_secs(2),
        Duration::from_millis(25),
        "local chaos grace window",
        || Instant::now() >= until,
    );
}

impl CloudChaosMonkey {
    fn step(
        &self,
        app: &mut ChaosApp,
        action: ChaosAction,
        ctx: &mut Ctx<ModelState>,
    ) -> Result<Value, Failure> {
        match action {
            ChaosAction::CloudRender { keep_warm, count } => {
                if !(1..=2).contains(&count) {
                    return Err(fail("render", format!("count {count} out of range 1..=2")));
                }
                let count = u32::try_from(count).map_err(|_| fail("render", "count overflow"))?;
                ctx.state.attempted_render = true;
                let pre_active = app.mock.active_owned_pods();
                let pre_hidden = app.mock.hidden_count();
                let pre_cleanup_faults = app.mock.cleanup_faults_pending();
                let pre_fault_armed = app.mock.create_faults_pending() > 0
                    || pre_cleanup_faults > 0
                    || app.mock.both_stocked_out()
                    || ledger_has_unconfirmed(&app.ledger_path)?;
                let dir_name = format!("out-{}-{}", ctx.step, ctx.state.render_count);
                ctx.state.render_count = ctx.state.render_count.saturating_add(1);
                let out_dir = app.sb.work_dir.join(&dir_name);
                let out_dir_s = out_dir.to_string_lossy().into_owned();
                let mut args = vec![
                    "--session".to_owned(),
                    SESSION.to_owned(),
                    "render.sequence".to_owned(),
                    "--provider".to_owned(),
                    PROVIDER.to_owned(),
                    "--preset".to_owned(),
                    "rtx5090,rtx4090".to_owned(),
                    "--count".to_owned(),
                    count.to_string(),
                    "--cloud-only".to_owned(),
                    "--width".to_owned(),
                    FRAME_W.to_string(),
                    "--height".to_owned(),
                    FRAME_H.to_string(),
                    "--frame_start".to_owned(),
                    "1".to_owned(),
                    "--frame_end".to_owned(),
                    "2".to_owned(),
                    "--samples".to_owned(),
                    "1".to_owned(),
                    "--out_dir".to_owned(),
                    out_dir_s,
                ];
                if keep_warm {
                    args.push("--keep-warm".to_owned());
                    args.push("300s".to_owned());
                }
                let refs: Vec<&str> = args.iter().map(String::as_str).collect();
                let out = app
                    .sb
                    .ba(&refs)
                    .map_err(|e| fail("render", format!("run render.sequence: {e:#}")))?;
                check_redaction(&mut ctx.state, &out, "render")?;
                if out.success() {
                    let value = out
                        .result()
                        .map_err(|e| fail("render", format!("{e:#}\n{}", out.summary())))?;
                    let frames = value
                        .get("frames_rendered")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    if frames != 2 {
                        return Err(fail(
                            "render",
                            format!("expected frames_rendered=2, got {value}"),
                        ));
                    }
                    validate_render_output(&out_dir, "render")?;
                    ctx.state.render_dirs.push(dir_name);
                    ctx.state.expect_zero_pods =
                        !keep_warm && pre_active == 0 && pre_hidden == 0 && pre_cleanup_faults == 0;
                    Ok(json!({
                        "rendered": true,
                        "keep_warm": keep_warm,
                        "frames_rendered": frames
                    }))
                } else if !pre_fault_armed {
                    Err(fail(
                        "render-unexpected",
                        format!("CloudRender failed with no armed fault:\n{}", out.summary()),
                    ))
                } else {
                    validate_error_envelope(&out, "render")?;
                    Ok(json!({"rendered": false, "exit": out.code}))
                }
            }
            ChaosAction::InjectCapacityOutage { sku } => {
                match sku {
                    0 => {
                        app.mock
                            .stockout_gpu(GPU_5090, 503, "out of stock capacity");
                        app.mock.clear_stockout(GPU_4090);
                    }
                    1 => {
                        app.mock
                            .stockout_gpu(GPU_5090, 503, "out of stock capacity");
                        app.mock
                            .stockout_gpu(GPU_4090, 503, "out of stock capacity");
                    }
                    2 => app.mock.clear_stockouts(),
                    _ => {
                        return Err(fail(
                            "capacity",
                            format!("unknown capacity outage sku {sku}"),
                        ));
                    }
                }
                Ok(json!({"capacity_outage": sku}))
            }
            ChaosAction::InjectHttp500 { target } => {
                match target {
                    0 => app
                        .mock
                        .arm_create_fault(CreateFault::BeforeCommit(HttpAction::Reply(
                            HttpResponse::json(500, &json!({"detail": "internal server error"})),
                        ))),
                    1 => app
                        .mock
                        .arm_delete_fault(DeleteFault::KeepAlive(HttpAction::Reply(
                            HttpResponse::json(500, &json!({"detail": "delete failed"})),
                        ))),
                    2 => app
                        .mock
                        .arm_list_fault(HttpAction::Reply(HttpResponse::json(
                            500,
                            &json!({"detail": "list failed"}),
                        ))),
                    3 => app
                        .mock
                        .arm_create_fault(CreateFault::BeforeCommit(HttpAction::Reply(
                            HttpResponse::json(
                                429,
                                &json!({"detail": "rate limited; out of stock capacity"}),
                            ),
                        ))),
                    _ => return Err(fail("http", format!("unknown HTTP fault target {target}"))),
                }
                Ok(json!({"fault": target}))
            }
            ChaosAction::KillCloudPod => {
                let killed = app.mock.kill_active_pod();
                if killed.is_some() {
                    wait_local_grace(Duration::from_millis(200));
                }
                Ok(json!({"killed": killed}))
            }
            ChaosAction::DropCreateReply => {
                app.mock
                    .arm_create_fault(CreateFault::CommitHiddenThen(HttpAction::DropConnection));
                Ok(json!({"armed": "drop-create-reply"}))
            }
            ChaosAction::Reconcile => {
                app.mock.publish_hidden();
                let pre_cleanup = app.mock.cleanup_faults_pending();
                let out = app
                    .sb
                    .ba(&[
                        "--session",
                        SESSION,
                        "farm",
                        "reconcile",
                        "--provider",
                        PROVIDER,
                    ])
                    .map_err(|e| fail("reconcile", format!("{e:#}")))?;
                check_redaction(&mut ctx.state, &out, "reconcile")?;
                if out.success() {
                    let value = out
                        .result()
                        .map_err(|e| fail("reconcile", format!("{e:#}\n{}", out.summary())))?;
                    let rows = value
                        .get("instances")
                        .and_then(Value::as_array)
                        .ok_or_else(|| {
                            fail("reconcile", format!("missing instances array: {value}"))
                        })?
                        .len();
                    Ok(json!({"ok": true, "instances": rows}))
                } else if pre_cleanup == 0 {
                    Err(fail(
                        "reconcile-unexpected",
                        format!(
                            "reconcile failed with no cleanup fault armed:\n{}",
                            out.summary()
                        ),
                    ))
                } else {
                    validate_error_envelope(&out, "reconcile")?;
                    Ok(json!({"ok": false, "exit": out.code}))
                }
            }
            ChaosAction::FarmDown => {
                app.mock.publish_hidden();
                let pre_cleanup = app.mock.cleanup_faults_pending();
                let out = app
                    .sb
                    .ba(&["--session", SESSION, "farm", "down", "--provider", PROVIDER])
                    .map_err(|e| fail("down", format!("{e:#}")))?;
                check_redaction(&mut ctx.state, &out, "down")?;
                if out.success() {
                    let value = out
                        .result()
                        .map_err(|e| fail("down", format!("{e:#}\n{}", out.summary())))?;
                    let rows = value
                        .get("instances")
                        .and_then(Value::as_array)
                        .ok_or_else(|| fail("down", format!("missing instances array: {value}")))?;
                    if !rows.is_empty() {
                        return Err(fail(
                            "down",
                            format!("farm down returned {} instance rows: {value}", rows.len()),
                        ));
                    }
                    ctx.state.expect_zero_pods = pre_cleanup == 0;
                    Ok(json!({"ok": true, "instances": 0}))
                } else if pre_cleanup == 0 {
                    Err(fail(
                        "down-unexpected",
                        format!(
                            "farm down failed with no cleanup fault armed:\n{}",
                            out.summary()
                        ),
                    ))
                } else {
                    validate_error_envelope(&out, "down")?;
                    Ok(json!({"ok": false, "exit": out.code}))
                }
            }
            ChaosAction::ClearFaults => {
                app.mock.clear_all_faults();
                Ok(json!({"cleared": true}))
            }
        }
    }
}

impl AppTest for CloudChaosMonkey {
    type App = ChaosApp;
    type Action = ChaosAction;
    type Reply = Value;
    type State = ModelState;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "bb_t26_cloud_chaos_monkey".into(),
            description: Some(
                "Seeded cloud chaos-monkey model over a loopback cloud provider and real ephemeral render pods: stockouts, HTTP faults, dropped create replies, pod kills, reconcile/down, ledger and zero-orphan invariants (M-BB-26)"
                    .into(),
            ),
            max_steps: Some(8),
            bug: Some(BUG.into()),
            ..Default::default()
        }
    }

    fn open(&self, ctx: &mut Ctx<ModelState>) -> Result<ChaosApp, Failure> {
        let label = "open";
        if require_cycles(PROP).is_none() {
            return Err(fail(
                label,
                "ba-cycles-worker required for cloud render pods",
            ));
        }
        require_blood(PROP);
        let bins = Bins::locate()
            .and_then(|b| b.for_cloud_mock())
            .map_err(|e| fail(label, format!("{e:#}")))?;
        let mock = ChaosCloudMock::new(bins.clone(), ctx.bug(BUG)).map_err(|e| fail(label, e))?;
        let mut sb = Sandbox::with_opts(
            "bb-t26-chaos",
            SandboxOpts {
                bins: Some(bins),
                extra_env: vec![
                    ("BAKU_FARM_MOCK_HTTP".to_owned(), mock.host_port()),
                    (KEY_ENV.to_owned(), KEY.to_owned()),
                ],
                timeout: Some(Duration::from_secs(45)),
                ..SandboxOpts::default()
            },
        )
        .map_err(|e| fail(label, format!("{e:#}")))?;
        sb.write_farm_policy(&json!({"loopback": true, "device": "CPU"}))
            .map_err(|e| fail(label, format!("{e:#}")))?;
        let studio = sb.root.join("studio");
        fs::create_dir_all(&studio)
            .map_err(|e| fail(label, format!("{}: {e}", studio.display())))?;
        sb.extra_env.push((
            "BAKU_FARM_ASSET_ROOT".to_owned(),
            studio.to_string_lossy().into_owned(),
        ));
        let add = sb
            .ba(&[
                "--session",
                SESSION,
                "farm",
                "provider",
                "add",
                PROVIDER,
                "--builtin",
                "runpod",
                "--api-key-env",
                KEY_ENV,
                "--image",
                IMAGE,
                "--funding-project",
                "isolated",
                "--namespace",
                "isolated",
                "--max-instances",
                "2",
                "--max-usd-per-hour",
                "20",
                "--max-total-usd",
                "50",
                "--funding-cap-usd",
                "50",
                "--idle-shutdown-s",
                "600",
                "--max-lifetime-s",
                "0",
            ])
            .map_err(|e| fail(label, format!("{e:#}")))?;
        check_redaction(&mut ctx.state, &add, "provider-add")?;
        add.expect_ok(&format!("{PROP}@{label}"))?;
        let add_json = add
            .result()
            .map_err(|e| fail(label, format!("{e:#}\n{}", add.summary())))?;
        if add_json.get("installed").and_then(Value::as_str) != Some(PROVIDER) {
            return Err(fail(
                label,
                format!("provider install output mismatch: {add_json}"),
            ));
        }
        let script = sb
            .write_file("scene.blood", SCENE_BLOOD)
            .map_err(|e| fail(label, format!("{e:#}")))?;
        let run = sb
            .run_blood_file(SESSION, &script, &["--no-qa"])
            .map_err(|e| fail(label, format!("{e:#}")))?;
        check_redaction(&mut ctx.state, &run, "scene")?;
        if !run.success() {
            return Err(fail(
                label,
                format!("scene build failed:\n{}", run.summary()),
            ));
        }
        let ledger_path = sb
            .state_dir
            .join(format!("farm/cloud/ledger-{PROVIDER}.bin"));
        let cloud_dir = sb.state_dir.join("farm/cloud");
        match read_ledger_checked(&ledger_path).map_err(|e| fail(label, e))? {
            Some(ledger) => {
                ctx.state.saw_ledger = true;
                ctx.state.spent_floor = ledger["spent_micro"].as_u64().unwrap_or(0);
            }
            None => ctx.state.saw_ledger = false,
        }
        Ok(ChaosApp {
            sb,
            mock,
            ledger_path,
            cloud_dir,
        })
    }

    fn choices(&self, app: &ChaosApp, ctx: &Ctx<ModelState>) -> Vec<Choice<ChaosAction>> {
        let render_choice = |name: &str, keep_warm: bool, weight: u32| {
            Choice::generated(
                name,
                g::object([
                    ("op", g::constant("CloudRender")),
                    ("keep_warm", g::constant(keep_warm)),
                    ("count", g::int(1, 2)),
                ]),
            )
            .weight(weight)
        };
        if !ctx.state.attempted_render {
            return vec![render_choice("CloudRender", false, 10)];
        }
        let mut out = vec![
            render_choice("CloudRender", false, 10),
            render_choice("CloudRenderWarm", true, 4),
            Choice::generated(
                "InjectCapacityOutage",
                g::object([
                    ("op", g::constant("InjectCapacityOutage")),
                    ("sku", g::int(0, 2)),
                ]),
            )
            .weight(4),
            Choice::generated(
                "InjectHttp500",
                g::object([
                    ("op", g::constant("InjectHttp500")),
                    ("target", g::int(0, 3)),
                ]),
            )
            .weight(4),
            Choice::exact(ChaosAction::DropCreateReply).weight(3),
            Choice::exact(ChaosAction::Reconcile).weight(4),
            Choice::exact(ChaosAction::FarmDown).weight(6),
            Choice::exact(ChaosAction::ClearFaults).weight(3),
        ];
        if app.mock.active_owned_pods() > 0 {
            out.push(Choice::exact(ChaosAction::KillCloudPod).weight(5));
        }
        out
    }

    fn act(
        &self,
        app: &mut ChaosApp,
        action: ChaosAction,
        ctx: &mut Ctx<ModelState>,
    ) -> Result<Value, Failure> {
        let result = self.step(app, action, ctx);
        if result.is_ok() {
            if app.mock.active_owned_pods() > 0 || app.mock.hidden_count() > 0 {
                ctx.state.expect_zero_pods = false;
            }
            sync_ledger(app, &mut ctx.state)?;
        }
        result
    }

    fn check(&self, app: &ChaosApp, ctx: &Ctx<ModelState>) -> Result<(), Failure> {
        let errs = app.mock.contract_errors();
        if !errs.is_empty() {
            return Err(fail("wire", format!("mock wire contract errors: {errs:?}")));
        }
        if !app.mock.foreign_alive() {
            return Err(fail("foreign", "pre-existing foreign pod was deleted"));
        }
        let active = app.mock.active_owned_pods();
        if active > MAX_INSTANCES {
            return Err(fail(
                "max-instances",
                format!("active owned pods {active} exceeded {MAX_INSTANCES}"),
            ));
        }
        if ctx.state.secret_leaked {
            return Err(fail("redaction", "secret leaked into CLI output"));
        }
        let ledger = match read_ledger_checked(&app.ledger_path) {
            Ok(Some(ledger)) => Some(ledger),
            Ok(None) => {
                if ctx.state.saw_ledger {
                    return Err(fail("ledger", "cloud ledger file missing"));
                }
                None
            }
            Err(err) => return Err(fail("ledger", err)),
        };
        let rows = ledger
            .as_ref()
            .map_or(0, |value| value["instances"].as_array().map_or(0, Vec::len));
        let spent = ledger
            .as_ref()
            .and_then(|value| value["spent_micro"].as_u64())
            .unwrap_or(0);
        if spent < ctx.state.spent_floor {
            return Err(fail(
                "ledger-spent",
                format!(
                    "spent_micro decreased from {} to {spent}",
                    ctx.state.spent_floor
                ),
            ));
        }
        if active > rows {
            return Err(fail(
                "ledger-pods",
                format!("{active} live owned pod(s) but only {rows} ledger row(s)"),
            ));
        }
        for dir_name in &ctx.state.render_dirs {
            validate_render_output(&app.sb.work_dir.join(dir_name), "check-render")?;
        }
        if ctx.state.expect_zero_pods {
            if active != 0 {
                return Err(fail(
                    "zero-pods",
                    format!("expected 0 active owned pods, observed {active}"),
                ));
            }
            if !app.mock.all_recorded_pids_dead() {
                return Err(fail(
                    "zero-pids",
                    "worker process still alive after clean teardown",
                ));
            }
        }
        Ok(())
    }

    fn finish(&self, app: &mut ChaosApp, ctx: &mut Ctx<ModelState>) -> Result<(), Failure> {
        let mut first_err: Option<Failure> = None;
        let mut note = |failure: Failure| {
            if first_err.is_none() {
                first_err = Some(failure);
            }
        };
        app.mock.clear_all_faults();
        app.mock.publish_hidden();
        match app
            .sb
            .ba(&["--session", SESSION, "farm", "down", "--provider", PROVIDER])
        {
            Ok(out) => {
                if let Err(e) = check_redaction(&mut ctx.state, &out, "finish-down") {
                    note(e);
                }
                if !out.success() {
                    match app.sb.ba(&[
                        "--session",
                        SESSION,
                        "farm",
                        "reconcile",
                        "--provider",
                        PROVIDER,
                    ]) {
                        Ok(rec) => {
                            if let Err(e) =
                                check_redaction(&mut ctx.state, &rec, "finish-reconcile")
                            {
                                note(e);
                            }
                            if !rec.success() {
                                note(fail(
                                    "finish-down",
                                    format!(
                                        "down and reconcile failed:\ndown={}\nreconcile={}",
                                        out.summary(),
                                        rec.summary()
                                    ),
                                ));
                            }
                        }
                        Err(e) => note(fail("finish-reconcile", format!("{e:#}"))),
                    }
                }
            }
            Err(e) => note(fail("finish-down", format!("{e:#}"))),
        }
        match app.sb.ba(&[
            "--session",
            SESSION,
            "farm",
            "status",
            "--provider",
            PROVIDER,
        ]) {
            Ok(out) => {
                if let Err(e) = check_redaction(&mut ctx.state, &out, "finish-status") {
                    note(e);
                }
                if let Err(e) = out.expect_ok(&format!("{PROP}@finish-status")) {
                    note(e);
                } else {
                    match out.result() {
                        Ok(status) => {
                            let rows = status["instances"].as_array().map_or(usize::MAX, Vec::len);
                            if rows != 0 {
                                note(fail(
                                    "finish-instances",
                                    format!(
                                        "farm status still lists {rows} instance row(s): {status}"
                                    ),
                                ));
                            }
                        }
                        Err(e) => note(fail("finish-status", format!("{e:#}\n{}", out.summary()))),
                    }
                }
            }
            Err(e) => note(fail("finish-status", format!("{e:#}"))),
        }
        let active = app.mock.active_owned_pods();
        if active != 0 {
            note(fail(
                "finish-pods",
                format!("{active} owned pod(s) remain alive on the provider"),
            ));
        }
        let hidden = app.mock.hidden_count();
        if hidden != 0 {
            note(fail(
                "finish-hidden",
                format!("{hidden} hidden pod(s) remain at finish"),
            ));
        }
        if !app.mock.all_recorded_pids_dead() {
            note(fail("finish-pids", "recorded worker pid still alive"));
        }
        if !app.mock.foreign_alive() {
            note(fail("finish-foreign", "foreign pod was deleted"));
        }
        let errs = app.mock.contract_errors();
        if !errs.is_empty() {
            note(fail(
                "finish-wire",
                format!("mock wire contract errors: {errs:?}"),
            ));
        }
        let use_locks = list_use_locks(&app.cloud_dir);
        if !use_locks.is_empty() {
            note(fail(
                "finish-use-locks",
                format!("leftover lock files after down: {use_locks:?}"),
            ));
        }
        app.sb.shutdown_session(SESSION);
        app.sb.stop_all();
        if let Err(e) = wait_until(
            Duration::from_secs(10),
            Duration::from_millis(25),
            "finish: sandbox runtime processes gone",
            || pids_with_runtime_env(&app.sb.runtime_dir).is_empty(),
        ) {
            note(fail("finish-runtime-pids", format!("{e:#}")));
        }
        match first_err {
            Some(failure) => Err(failure),
            None => Ok(()),
        }
    }
}
