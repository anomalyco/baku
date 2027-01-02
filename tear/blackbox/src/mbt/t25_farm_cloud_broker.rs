//! T25 black-box MBT models: cloud provider registry state machine
//! (`bb_t25_cloud_registry`) and cloud lease/ledger lifecycle state machine
//! (`bb_t25_cloud_pool`). Both inject real faults under `--plant-bug`.

use ba_tear_bb::locks::process_alive;
use ba_tear_bb::mock_http::{HttpAction, HttpRequest, HttpResponse, MockHttpServer};
use ba_tear_bb::{
    AppTest, Bins, Choice, Ctx, Sandbox, SandboxOpts, cloud_mock_enabled, gpu_enabled, test,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fs;
use std::path::Path;
use std::process::{Child, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tear_host::{ErasedTest, Failure, TestInfo, g};

const KEY: &str = "baku-mock-key";
const KEY_ENV: &str = "BAKU_MOCK_API_KEY";
const IMAGE: &str = "example.org/team/worker@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const GPU: &str = "NVIDIA GeForce RTX 5090";
const REG_BUG: &str = "cloud-registry-stale-image";
const POOL_BUG: &str = "cloud-forget-intent";

const REG_IMAGES: [&str; 3] = [
    "registry.example/team/worker:1.2.3",
    "example.org/team/worker@sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
    "ghcr.io/anomalyco/baku-worker:latest",
];
const REG_BUILTIN_PRESETS: [&str; 3] = ["l40s", "rtx4090", "rtx5090"];
const REG_PRESET_NAMES: [&str; 2] = ["extra1", "extra2"];
const REG_PRESET_FILES: [(&str, &str); 2] = [
    (
        "preset-extra1.json",
        r#"{"gpu":"NVIDIA A100","vram_gb":80,"disk_gb":50,"cloud":"SECURE","max_usd_per_hour":"2"}"#,
    ),
    (
        "preset-extra2.json",
        r#"{"gpu":"NVIDIA H100","vram_gb":80,"disk_gb":50,"cloud":"SECURE","max_usd_per_hour":"2.5"}"#,
    ),
];

pub fn tests() -> Vec<Box<dyn ErasedTest>> {
    if gpu_enabled() {
        return Vec::new();
    }
    let mut out = vec![test(CloudRegistry)];
    if cloud_mock_enabled() {
        out.push(test(CloudPool));
    }
    out
}

fn ff(id: &str, message: impl Into<String>) -> Failure {
    Failure::assert(id, message)
}

fn reg_image(idx: i64) -> Option<&'static str> {
    usize::try_from(idx)
        .ok()
        .and_then(|i| REG_IMAGES.get(i).copied())
}

fn reg_other_image_idx(idx: i64) -> i64 {
    (idx + 1).rem_euclid(3)
}

fn provider_add_args(
    image: &str,
    key_env: &str,
    max_instances: &str,
    idle: &str,
    lifetime: &str,
    total: &str,
    cap: Option<&str>,
) -> Vec<String> {
    let mut args = vec![
        "--session".to_owned(),
        "film".to_owned(),
        "farm".to_owned(),
        "provider".to_owned(),
        "add".to_owned(),
        "lab".to_owned(),
        "--builtin".to_owned(),
        "runpod".to_owned(),
        "--api-key-env".to_owned(),
        key_env.to_owned(),
        "--image".to_owned(),
        image.to_owned(),
        "--funding-project".to_owned(),
        "isolated".to_owned(),
        "--max-instances".to_owned(),
        max_instances.to_owned(),
        "--max-usd-per-hour".to_owned(),
        "20".to_owned(),
        "--max-total-usd".to_owned(),
        total.to_owned(),
        "--idle-shutdown-s".to_owned(),
        idle.to_owned(),
        "--max-lifetime-s".to_owned(),
        lifetime.to_owned(),
    ];
    if let Some(cap) = cap {
        args.push("--funding-cap-usd".to_owned());
        args.push(cap.to_owned());
    }
    args
}

// ---------------------------------------------------------------------------
// bb_t25_cloud_registry
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default, Serialize)]
struct RegState {
    installed: bool,
    image_idx: i64,
    presets: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
enum RegAction {
    Add { image_idx: i64 },
    InvalidAdd { kind: i64 },
    SetImage { image_idx: i64 },
    AddPreset { preset_idx: i64 },
    Remove,
}

struct RegApp {
    sb: Sandbox,
}

struct CloudRegistry;

impl AppTest for CloudRegistry {
    type App = RegApp;
    type Action = RegAction;
    type Reply = Value;
    type State = RegState;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "bb_t25_cloud_registry".into(),
            description: Some(
                "Cloud provider registry CRUD/validation model (P-BB-25-1 / M-BB-25-2)".into(),
            ),
            max_steps: Some(10),
            bug: Some(REG_BUG.into()),
            ..Default::default()
        }
    }

    fn open(&self, _ctx: &mut Ctx<Self::State>) -> Result<RegApp, Failure> {
        let sb = Sandbox::new("bb-reg").map_err(|e| ff("M-BB-25-2@open", format!("{e:#}")))?;
        for (name, body) in REG_PRESET_FILES {
            sb.write_file(name, body)
                .map_err(|e| ff("M-BB-25-2@open", format!("{e:#}")))?;
        }
        Ok(RegApp { sb })
    }

    fn choices(&self, _app: &RegApp, ctx: &Ctx<RegState>) -> Vec<Choice<RegAction>> {
        let mut out = Vec::new();
        if !ctx.state.installed {
            out.push(
                Choice::generated(
                    "Add",
                    g::object([
                        ("op", g::constant("Add")),
                        ("image_idx", g::int(0, 2)),
                    ]),
                )
                .weight(8),
            );
            out.push(
                Choice::generated(
                    "InvalidAdd",
                    g::object([
                        ("op", g::constant("InvalidAdd")),
                        ("kind", g::int(0, 5)),
                    ]),
                )
                .weight(3),
            );
        } else {
            for idx in 0..3i64 {
                if idx != ctx.state.image_idx {
                    out.push(
                        Choice::exact(RegAction::SetImage { image_idx: idx }).weight(6),
                    );
                }
            }
            if ctx.state.presets.len() < REG_PRESET_NAMES.len() {
                out.push(
                    Choice::exact(RegAction::AddPreset {
                        preset_idx: ctx.state.presets.len() as i64,
                    })
                    .weight(4),
                );
            }
            out.push(
                Choice::generated(
                    "InvalidAdd",
                    g::object([
                        ("op", g::constant("InvalidAdd")),
                        ("kind", g::int(0, 5)),
                    ]),
                )
                .weight(2),
            );
            out.push(Choice::exact(RegAction::Remove).weight(1));
        }
        out
    }

    fn act(
        &self,
        app: &mut RegApp,
        action: RegAction,
        ctx: &mut Ctx<Self::State>,
    ) -> Result<Value, Failure> {
        let prop = "M-BB-25-2@registry";
        match action {
            RegAction::Add { image_idx } => {
                if ctx.state.installed {
                    return Err(ff(prop, "add requested while provider is installed"));
                }
                let image = reg_image(image_idx).ok_or_else(|| ff(prop, "image index"))?;
                let cli_image = if ctx.bug(REG_BUG) {
                    reg_image(reg_other_image_idx(image_idx))
                        .ok_or_else(|| ff(prop, "image index"))?
                } else {
                    image
                };
                let args = provider_add_args(
                    cli_image,
                    "BAKU_LAB_API_KEY",
                    "2",
                    "600",
                    "0",
                    "50",
                    Some("50"),
                );
                let refs: Vec<&str> = args.iter().map(String::as_str).collect();
                let out = app
                    .sb
                    .ba(&refs)
                    .map_err(|e| ff(prop, format!("{e:#}")))?;
                out.expect_ok(prop)?;
                let value = out.json().map_err(|e| ff(prop, e.to_string()))?;
                if value["installed"] != "lab" {
                    return Err(Failure::mismatch(prop, "lab", &value["installed"]));
                }
                ctx.state.installed = true;
                ctx.state.image_idx = image_idx;
                ctx.state.presets.clear();
                Ok(value)
            }
            RegAction::InvalidAdd { kind } => {
                let args = match kind {
                    0 => provider_add_args("latest", "BAKU_LAB_API_KEY", "2", "600", "0", "50", Some("50")),
                    1 => provider_add_args(REG_IMAGES[0], "BAKU__API_KEY", "2", "600", "0", "50", Some("50")),
                    2 => provider_add_args(REG_IMAGES[0], "BAKU_LAB_API_KEY", "2", "0", "0", "50", Some("50")),
                    3 => provider_add_args(REG_IMAGES[0], "BAKU_LAB_API_KEY", "0", "600", "0", "50", Some("50")),
                    4 => provider_add_args(REG_IMAGES[0], "BAKU_LAB_API_KEY", "2", "600", "5", "50", Some("50")),
                    5 => provider_add_args(REG_IMAGES[0], "BAKU_LAB_API_KEY", "2", "600", "0", "50", Some("60")),
                    _ => return Err(ff(prop, "unknown invalid-add kind")),
                };
                let refs: Vec<&str> = args.iter().map(String::as_str).collect();
                let out = app
                    .sb
                    .ba(&refs)
                    .map_err(|e| ff(prop, format!("{e:#}")))?;
                out.expect_err(prop)?;
                let envelope = out.err_json().map_err(|e| ff(prop, e.to_string()))?;
                if envelope["ok"] != false
                    || envelope["error"]["code"] != "VALIDATION_ERROR"
                {
                    return Err(Failure::assert(
                        prop,
                        format!("unexpected rejection envelope: {envelope}"),
                    ));
                }
                Ok(json!({"rejected": kind}))
            }
            RegAction::SetImage { image_idx } => {
                if !ctx.state.installed {
                    return Err(ff(prop, "set-image requested while not installed"));
                }
                let image = reg_image(image_idx).ok_or_else(|| ff(prop, "image index"))?;
                let cli_image = if ctx.bug(REG_BUG) {
                    reg_image(ctx.state.image_idx).unwrap_or(REG_IMAGES[0])
                } else {
                    image
                };
                let out = app
                    .sb
                    .ba(&[
                        "--session",
                        "film",
                        "farm",
                        "provider",
                        "set-image",
                        "lab",
                        cli_image,
                    ])
                    .map_err(|e| ff(prop, format!("{e:#}")))?;
                out.expect_ok(prop)?;
                let value = out.json().map_err(|e| ff(prop, e.to_string()))?;
                ctx.state.image_idx = image_idx;
                Ok(value)
            }
            RegAction::AddPreset { preset_idx } => {
                if !ctx.state.installed {
                    return Err(ff(prop, "preset requested while not installed"));
                }
                let idx = usize::try_from(preset_idx).map_err(|_| ff(prop, "preset index"))?;
                let name = *REG_PRESET_NAMES
                    .get(idx)
                    .ok_or_else(|| ff(prop, "preset index"))?;
                let (file, _) = *REG_PRESET_FILES
                    .get(idx)
                    .ok_or_else(|| ff(prop, "preset file"))?;
                let path = app.sb.path(file).to_string_lossy().into_owned();
                let out = app
                    .sb
                    .ba(&[
                        "--session",
                        "film",
                        "farm",
                        "provider",
                        "preset",
                        "lab",
                        name,
                        &path,
                    ])
                    .map_err(|e| ff(prop, format!("{e:#}")))?;
                out.expect_ok(prop)?;
                let value = out.json().map_err(|e| ff(prop, e.to_string()))?;
                ctx.state.presets.push((*name).to_owned());
                Ok(value)
            }
            RegAction::Remove => {
                let out = app
                    .sb
                    .ba(&["--session", "film", "farm", "provider", "rm", "lab"])
                    .map_err(|e| ff(prop, format!("{e:#}")))?;
                out.expect_ok(prop)?;
                let value = out.json().map_err(|e| ff(prop, e.to_string()))?;
                ctx.state.installed = false;
                ctx.state.presets.clear();
                ctx.state.image_idx = 0;
                Ok(value)
            }
        }
    }

    fn check(&self, app: &RegApp, ctx: &Ctx<RegState>) -> Result<(), Failure> {
        let prop = "M-BB-25-2@registry";
        let out = app
            .sb
            .ba(&["--session", "film", "farm", "provider", "list"])
            .map_err(|e| ff(prop, format!("{e:#}")))?;
        out.expect_ok(prop)?;
        let list = out.json().map_err(|e| ff(prop, e.to_string()))?;
        let expected_installed = if ctx.state.installed {
            json!(["lab"])
        } else {
            json!([])
        };
        if list["installed"] != expected_installed {
            return Err(Failure::mismatch(
                prop,
                expected_installed,
                &list["installed"],
            ));
        }
        let provider_path = app.sb.config_home.join("baku/farm/providers/lab.json");
        if ctx.state.installed {
            let out = app
                .sb
                .ba(&["--session", "film", "farm", "provider", "show", "lab"])
                .map_err(|e| ff(prop, format!("{e:#}")))?;
            out.expect_ok(prop)?;
            let show = out.json().map_err(|e| ff(prop, e.to_string()))?;
            let expected_image = reg_image(ctx.state.image_idx).unwrap_or("");
            if show["image"].as_str() != Some(expected_image) {
                return Err(Failure::mismatch(prop, expected_image, &show["image"]));
            }
            let mut expected_presets: Vec<String> =
                REG_BUILTIN_PRESETS.iter().map(|s| (*s).to_owned()).collect();
            expected_presets.extend(ctx.state.presets.iter().cloned());
            expected_presets.sort();
            let mut actual: Vec<String> = show["presets"]
                .as_object()
                .map(|map| map.keys().cloned().collect())
                .unwrap_or_default();
            actual.sort();
            if actual != expected_presets {
                return Err(Failure::mismatch(prop, expected_presets, actual));
            }
            if show["limits"]["max_instances"].as_u64() != Some(2)
                || show["limits"]["max_total_usd"].as_str() != Some("50")
                || show["funding_cap_usd"].as_str() != Some("50")
            {
                return Err(Failure::assert(prop, format!("provider limits drifted: {show}")));
            }
            let raw = fs::read_to_string(&provider_path).map_err(|e| ff(prop, e.to_string()))?;
            let wrapper: Value =
                serde_json::from_str(&raw).map_err(|e| ff(prop, e.to_string()))?;
            if wrapper.get("config").is_none()
                || wrapper["config"]["api_key_env"].as_str() != Some("BAKU_LAB_API_KEY")
                || wrapper["project"].as_str() != Some("isolated")
            {
                return Err(Failure::assert(prop, "provider wrapper JSON malformed"));
            }
        } else if provider_path.exists() {
            return Err(Failure::assert(prop, "provider file remains after rm"));
        }
        let providers_dir = app.sb.config_home.join("baku/farm/providers");
        if let Ok(entries) = fs::read_dir(&providers_dir) {
            for entry in entries.flatten() {
                if entry.file_name().to_string_lossy().ends_with(".binding") {
                    return Err(Failure::assert(prop, "unexpected .binding file created"));
                }
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// bb_t25_cloud_pool
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default, Serialize)]
struct PoolState {
    pods: u32,
    total_created: u32,
    total_deleted: u32,
    spent_floor: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
enum PoolAction {
    Up { count: i64 },
    TinyBudget { count: i64 },
    Down,
    Reconcile,
}

struct PoolPod {
    sb: Sandbox,
    child: Child,
    pid: u32,
    killed: bool,
}

impl PoolPod {
    fn spawn(bins: &Bins, token: &str) -> Result<Self, String> {
        let sb = Sandbox::with_opts(
            "bb-pool-pod",
            SandboxOpts {
                bins: Some(bins.clone()),
                timeout: Some(Duration::from_secs(30)),
                ..SandboxOpts::default()
            },
        )
        .map_err(|e| format!("{e:#}"))?;
        sb.write_farm_policy(&json!({"loopback": true, "device": "CPU"}))
            .map_err(|e| format!("{e:#}"))?;
        let log = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(sb.logs_dir.join("pod.log"))
            .map_err(|e| e.to_string())?;
        let mut cmd = sb.ba_cmd();
        cmd.args(["worker", "join", "--token", "--ephemeral"])
            .env("BAKU_JOIN_TOKEN", token)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::from(log));
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }
        let child = cmd.spawn().map_err(|e| e.to_string())?;
        let pid = child.id();
        Ok(Self {
            sb,
            child,
            pid,
            killed: false,
        })
    }

    fn live(&self) -> bool {
        !self.killed && process_alive(self.pid)
    }

    fn kill(&mut self) {
        if self.killed {
            return;
        }
        self.killed = true;
        if let Ok(pgid) = i32::try_from(self.pid)
            && pgid > 1
        {
            // SAFETY: this child leads its own process group; it has not been reaped yet.
            unsafe {
                libc::killpg(pgid, libc::SIGKILL);
            }
        }
        let _ = self.child.wait();
        self.sb.stop_all();
    }
}

impl Drop for PoolPod {
    fn drop(&mut self) {
        self.kill();
    }
}

#[derive(Default, Clone, Copy, Debug)]
struct PoolCounts {
    requests: usize,
    quotes: usize,
    creates: usize,
    deletes: usize,
}

struct PoolMachine {
    id: String,
    tag: String,
    pod: Option<PoolPod>,
    pid: u32,
}

struct PoolMockState {
    bins: Bins,
    expected_host: String,
    counts: PoolCounts,
    machines: Vec<PoolMachine>,
    contract_errors: Vec<String>,
}

struct PoolMock {
    server: MockHttpServer,
    state: Arc<Mutex<PoolMockState>>,
}

fn valid_tag(tag: &str) -> bool {
    let hex = |s: &str, n: usize| {
        s.len() == n
            && s.bytes()
                .all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f'))
    };
    tag.strip_prefix("ba-")
        .and_then(|s| s.split_once('-'))
        .is_some_and(|(a, b)| hex(a, 12) && hex(b, 16))
}

impl PoolMock {
    fn new(bins: Bins) -> Result<Self, String> {
        let state = Arc::new(Mutex::new(PoolMockState {
            bins,
            expected_host: String::new(),
            counts: PoolCounts::default(),
            machines: Vec::new(),
            contract_errors: Vec::new(),
        }));
        let shared = Arc::clone(&state);
        let server = MockHttpServer::start(move |req| match shared.lock() {
            Ok(mut guard) => guard.handle(req),
            Err(_) => HttpAction::Reply(HttpResponse::json(
                500,
                &json!({"detail": "poisoned mock state"}),
            )),
        })
        .map_err(|e| format!("{e:#}"))?;
        let host = server.host_port();
        if let Ok(mut guard) = state.lock() {
            guard.expected_host = host;
        }
        Ok(Self { server, state })
    }

    fn host_port(&self) -> String {
        self.server.host_port()
    }

    fn counts(&self) -> PoolCounts {
        self.state.lock().map(|g| g.counts).unwrap_or_default()
    }

    fn contract_errors(&self) -> Vec<String> {
        self.state
            .lock()
            .map(|g| g.contract_errors.clone())
            .unwrap_or_default()
    }

    fn live_pods(&self) -> usize {
        self.state
            .lock()
            .map(|g| {
                g.machines
                    .iter()
                    .filter(|m| m.pod.as_ref().is_some_and(|pod| pod.live()))
                    .count()
            })
            .unwrap_or(0)
    }

    fn all_recorded_pids_dead(&self) -> bool {
        self.state
            .lock()
            .is_ok_and(|g| g.machines.iter().all(|m| !process_alive(m.pid)))
    }
}

impl Drop for PoolMock {
    fn drop(&mut self) {
        if let Ok(mut state) = self.state.lock() {
            for machine in &mut state.machines {
                let _ = machine.pod.take();
            }
        }
    }
}

impl PoolMockState {
    fn reject(&mut self, message: String) -> HttpAction {
        self.contract_errors.push(message.clone());
        HttpAction::Reply(HttpResponse::json(400, &json!({"detail": message})))
    }

    fn row(&self, id: &str, tag: &str) -> Value {
        json!({
            "id": id,
            "name": tag,
            "gpu": {"id": GPU, "count": 1},
            "cloud": "SECURE",
            "cost": 0.89,
            "status": "RUNNING"
        })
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

    fn handle(&mut self, req: &HttpRequest) -> HttpAction {
        self.counts.requests += 1;
        if let Err(message) = self.validate_headers(req) {
            return self.reject(message);
        }
        if req.method == "GET" {
            if let Some(gpu_enc) = req.target.strip_prefix("/v2/catalog/gpus/") {
                self.counts.quotes += 1;
                let gpu = gpu_enc.replace("%20", " ");
                return HttpAction::Reply(HttpResponse::json(
                    200,
                    &json!({
                        "id": gpu,
                        "memory": 32,
                        "secure": true,
                        "price": {"secure": 0.89}
                    }),
                ));
            }
            if req.target == "/v2/pods" {
                let rows: Vec<Value> = self
                    .machines
                    .iter()
                    .filter(|m| m.pod.is_some())
                    .map(|m| self.row(&m.id, &m.tag))
                    .collect();
                return HttpAction::Reply(HttpResponse::json(
                    200,
                    &json!({"pods": rows, "pagination": {"hasNextPage": false, "nextCursor": null}}),
                ));
            }
            if let Some(id) = req.target.strip_prefix("/v2/pods/") {
                if let Some(machine) = self.machines.iter().find(|m| m.id == id && m.pod.is_some())
                {
                    let row = self.row(&machine.id, &machine.tag);
                    return HttpAction::Reply(HttpResponse::json(200, &row));
                }
                return HttpAction::Reply(HttpResponse::json(404, &Value::Null));
            }
        }
        if req.method == "POST" && req.target == "/v2/pods" {
            let Ok(body) = req.json() else {
                return self.reject("invalid create JSON".into());
            };
            let Some(tag) = body.pointer("/name").and_then(Value::as_str) else {
                return self.reject("missing create tag".into());
            };
            let Some(token) = body
                .pointer("/env/BAKU_JOIN_TOKEN")
                .and_then(Value::as_str)
            else {
                return self.reject("missing create token".into());
            };
            if !valid_tag(tag) || !token.starts_with("bkt1_") || token.len() > 8192 {
                return self.reject("invalid create identity".into());
            }
            let expected = json!({
                "name": tag,
                "image": IMAGE,
                "env": {"BAKU_JOIN_TOKEN": token},
                "gpu": {"id": GPU, "count": 1},
                "cloud": "SECURE",
                "disk": 50,
                "ports": [],
                "restarts": {"policy": "NEVER", "terminateOnExit": true}
            });
            if body != expected {
                return self.reject("create payload does not match provider contract".into());
            }
            let pod = match PoolPod::spawn(&self.bins, token) {
                Ok(pod) => pod,
                Err(err) => return self.reject(format!("pod spawn failed: {err}")),
            };
            let pid = pod.pid;
            let id = format!("mockpod{:07}", self.machines.len() + 1);
            let row = self.row(&id, tag);
            self.machines.push(PoolMachine {
                id,
                tag: tag.to_owned(),
                pod: Some(pod),
                pid,
            });
            self.counts.creates += 1;
            return HttpAction::Reply(HttpResponse::json(200, &row));
        }
        if req.method == "DELETE"
            && let Some(id) = req.target.strip_prefix("/v2/pods/")
        {
            let Some(idx) = self.machines.iter().position(|m| m.id == id) else {
                return self.reject(format!("delete for foreign id {id}"));
            };
            if self.machines[idx].pod.take().is_none() {
                return self.reject(format!("duplicate delete {id}"));
            }
            self.counts.deletes += 1;
            return HttpAction::Reply(HttpResponse::empty(204));
        }
        self.reject(format!("unexpected request {} {}", req.method, req.target))
    }
}

fn read_ledger_file(path: &Path) -> Result<Value, String> {
    let data = fs::read(path).map_err(|e| e.to_string())?;
    if data.len() <= 32 {
        return Err("ledger too short".into());
    }
    let (payload, stored) = data.split_at(data.len() - 32);
    let hash = blake3::Hasher::new_derive_key("Baku cloud farm ledger v1")
        .update(b"lab")
        .update(&[0])
        .update(payload)
        .finalize();
    if hash.as_bytes() != stored {
        return Err("ledger checksum mismatch".into());
    }
    serde_json::from_slice(payload).map_err(|e| e.to_string())
}

fn use_lock_files(sb: &Sandbox) -> Vec<String> {
    let dir = sb.state_dir.join("farm/cloud");
    let mut files: Vec<String> = fs::read_dir(dir)
        .map(|entries| {
            entries
                .flatten()
                .filter_map(|entry| {
                    let name = entry.file_name().to_string_lossy().into_owned();
                    name.ends_with(".use").then_some(name)
                })
                .collect()
        })
        .unwrap_or_default();
    files.sort();
    files
}

struct PoolApp {
    sb: Sandbox,
    mock: PoolMock,
}

struct CloudPool;

impl AppTest for CloudPool {
    type App = PoolApp;
    type Action = PoolAction;
    type Reply = Value;
    type State = PoolState;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "bb_t25_cloud_pool".into(),
            description: Some(
                "Cloud lease/ledger/admission/teardown model (P-BB-25-4 / P-BB-25-9 / M-BB-25-1)"
                    .into(),
            ),
            max_steps: Some(8),
            bug: Some(POOL_BUG.into()),
            ..Default::default()
        }
    }

    fn open(&self, _ctx: &mut Ctx<Self::State>) -> Result<PoolApp, Failure> {
        let prop = "M-BB-25-1@open";
        let bins = Bins::locate()
            .and_then(|b| b.for_cloud_mock())
            .map_err(|e| ff(prop, format!("{e:#}")))?;
        let mock = PoolMock::new(bins.clone()).map_err(|e| ff(prop, e))?;
        let mut sb = Sandbox::with_opts(
            "bb-pool",
            SandboxOpts {
                bins: Some(bins),
                extra_env: vec![
                    ("BAKU_FARM_MOCK_HTTP".to_owned(), mock.host_port()),
                    (KEY_ENV.to_owned(), KEY.to_owned()),
                ],
                timeout: Some(Duration::from_secs(90)),
                ..SandboxOpts::default()
            },
        )
        .map_err(|e| ff(prop, format!("{e:#}")))?;
        sb.write_farm_policy(&json!({"loopback": true, "device": "CPU"}))
            .map_err(|e| ff(prop, format!("{e:#}")))?;
        let studio = sb.root.join("studio");
        fs::create_dir_all(&studio).map_err(|e| ff(prop, e.to_string()))?;
        sb.extra_env.push((
            "BAKU_FARM_ASSET_ROOT".to_owned(),
            studio.to_string_lossy().into_owned(),
        ));
        let out = sb
            .ba(&[
                "--session",
                "film",
                "farm",
                "provider",
                "add",
                "lab",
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
                "--funding-cap-usd",
                "50",
                "--max-instances",
                "2",
                "--max-usd-per-hour",
                "20",
                "--max-total-usd",
                "50",
                "--idle-shutdown-s",
                "600",
                "--max-lifetime-s",
                "0",
            ])
            .map_err(|e| ff(prop, format!("{e:#}")))?;
        out.expect_ok(prop)?;
        Ok(PoolApp { sb, mock })
    }

    fn choices(&self, _app: &PoolApp, _ctx: &Ctx<PoolState>) -> Vec<Choice<PoolAction>> {
        vec![
            Choice::generated(
                "Up",
                g::object([
                    ("op", g::constant("Up")),
                    ("count", g::int(1, 3)),
                ]),
            )
            .weight(10),
            Choice::generated(
                "TinyBudget",
                g::object([
                    ("op", g::constant("TinyBudget")),
                    ("count", g::int(1, 2)),
                ]),
            )
            .weight(2),
            Choice::exact(PoolAction::Down).weight(4),
            Choice::exact(PoolAction::Reconcile).weight(2),
        ]
    }

    fn act(
        &self,
        app: &mut PoolApp,
        action: PoolAction,
        ctx: &mut Ctx<Self::State>,
    ) -> Result<Value, Failure> {
        let prop = "M-BB-25-1@liabilities";
        let ledger_path = app.sb.state_dir.join("farm/cloud/ledger-lab.bin");
        match action {
            PoolAction::Up { count } => {
                if !(1..=3).contains(&count) {
                    return Err(ff(prop, "up count out of range"));
                }
                let count = u32::try_from(count).map_err(|_| ff(prop, "count"))?;
                let pods = ctx.state.pods;
                let new_pods = count.saturating_sub(pods);
                let accepted = pods + new_pods <= 2;
                let snapshot = fs::read(&ledger_path).ok();
                let count_s = count.to_string();
                let out = app
                    .sb
                    .ba(&[
                        "--session",
                        "film",
                        "farm",
                        "up",
                        "--provider",
                        "lab",
                        "--preset",
                        "rtx5090",
                        "--count",
                        &count_s,
                        "--keep-warm",
                        "300s",
                    ])
                    .map_err(|e| ff(prop, format!("{e:#}")))?;
                if accepted {
                    out.expect_ok(prop)?;
                    let value = out.json().map_err(|e| ff(prop, e.to_string()))?;
                    if value["created"].as_u64() != Some(u64::from(new_pods)) {
                        return Err(Failure::mismatch(prop, new_pods, &value["created"]));
                    }
                    let reused = pods.min(count);
                    if value["reused"].as_u64() != Some(u64::from(reused)) {
                        return Err(Failure::mismatch(prop, reused, &value["reused"]));
                    }
                    ctx.state.pods += new_pods;
                    ctx.state.total_created += new_pods;
                    if ctx.bug(POOL_BUG) {
                        match snapshot {
                            Some(bytes) => {
                                fs::write(&ledger_path, bytes)
                                    .map_err(|e| ff(prop, e.to_string()))?;
                            }
                            None => {
                                let _ = fs::remove_file(&ledger_path);
                            }
                        }
                    }
                    Ok(value)
                } else {
                    out.expect_err(prop)?;
                    let envelope = out.err_json().map_err(|e| ff(prop, e.to_string()))?;
                    if envelope["ok"] != false
                        || envelope["error"]["code"] != "VALIDATION_ERROR"
                    {
                        return Err(Failure::assert(
                            prop,
                            format!("expected admission rejection: {envelope}"),
                        ));
                    }
                    Ok(envelope)
                }
            }
            PoolAction::TinyBudget { count } => {
                if !(1..=2).contains(&count) {
                    return Err(ff(prop, "tiny budget count out of range"));
                }
                let count = u32::try_from(count).map_err(|_| ff(prop, "count"))?;
                let new_pods = count.saturating_sub(ctx.state.pods);
                let count_s = count.to_string();
                let out = app
                    .sb
                    .ba(&[
                        "--session",
                        "film",
                        "farm",
                        "up",
                        "--provider",
                        "lab",
                        "--preset",
                        "rtx5090",
                        "--count",
                        &count_s,
                        "--keep-warm",
                        "300s",
                        "--max-usd",
                        "0.01",
                    ])
                    .map_err(|e| ff(prop, format!("{e:#}")))?;
                if new_pods == 0 {
                    // --max-usd only tightens the new reservation (docs/cloud-farm.md);
                    // reusing already-warm pods adds zero reservation and creates zero pods.
                    out.expect_ok(prop)?;
                    let value = out.json().map_err(|e| ff(prop, e.to_string()))?;
                    if value["created"].as_u64() != Some(0) {
                        return Err(Failure::mismatch(prop, 0, &value["created"]));
                    }
                    if value["reused"].as_u64() != Some(u64::from(count)) {
                        return Err(Failure::mismatch(prop, count, &value["reused"]));
                    }
                    Ok(value)
                } else {
                    out.expect_err(prop)?;
                    let envelope = out.err_json().map_err(|e| ff(prop, e.to_string()))?;
                    if envelope["ok"] != false
                        || envelope["error"]["code"] != "VALIDATION_ERROR"
                    {
                        return Err(Failure::assert(
                            prop,
                            format!("expected budget rejection: {envelope}"),
                        ));
                    }
                    Ok(envelope)
                }
            }
            PoolAction::Down => {
                let out = app
                    .sb
                    .ba(&["--session", "film", "farm", "down", "--provider", "lab"])
                    .map_err(|e| ff(prop, format!("{e:#}")))?;
                out.expect_ok(prop)?;
                let value = out.json().map_err(|e| ff(prop, e.to_string()))?;
                if value["instances"] != json!([]) {
                    return Err(Failure::assert(prop, "down left ledger rows behind"));
                }
                let before = ctx.state.pods;
                if before > 0 {
                    ctx.state.total_deleted += before;
                    ctx.state.spent_floor += 125_000 * u64::from(before);
                }
                ctx.state.pods = 0;
                Ok(value)
            }
            PoolAction::Reconcile => {
                let out = app
                    .sb
                    .ba(&[
                        "--session",
                        "film",
                        "farm",
                        "reconcile",
                        "--provider",
                        "lab",
                    ])
                    .map_err(|e| ff(prop, format!("{e:#}")))?;
                out.expect_ok(prop)?;
                out.json().map_err(|e| ff(prop, e.to_string()))
            }
        }
    }

    fn check(&self, app: &PoolApp, ctx: &Ctx<PoolState>) -> Result<(), Failure> {
        let ledger_path = app.sb.state_dir.join("farm/cloud/ledger-lab.bin");
        let ledger = read_ledger_file(&ledger_path).map_err(|e| ff("M-BB-25-1@liabilities", e))?;
        let rows = ledger["instances"]
            .as_array()
            .and_then(|a| u32::try_from(a.len()).ok())
            .unwrap_or(u32::MAX);
        if rows != ctx.state.pods {
            return Err(Failure::mismatch(
                "M-BB-25-1@liabilities",
                ctx.state.pods,
                rows,
            ));
        }
        let live = app.mock.live_pods();
        if live != rows as usize {
            return Err(Failure::mismatch("M-BB-25-1@zero-pods", rows, live));
        }
        let spent = ledger["spent_micro"].as_u64().unwrap_or(0);
        if spent < ctx.state.spent_floor {
            return Err(Failure::mismatch(
                "M-BB-25-1@spent",
                ctx.state.spent_floor,
                spent,
            ));
        }
        let counts = app.mock.counts();
        if u32::try_from(counts.creates).unwrap_or(u32::MAX) != ctx.state.total_created {
            return Err(Failure::mismatch(
                "M-BB-25-1@no-duplicate-create",
                ctx.state.total_created,
                counts.creates,
            ));
        }
        if u32::try_from(counts.deletes).unwrap_or(u32::MAX) != ctx.state.total_deleted {
            return Err(Failure::mismatch(
                "M-BB-25-1@zero-pods",
                ctx.state.total_deleted,
                counts.deletes,
            ));
        }
        let errs = app.mock.contract_errors();
        if !errs.is_empty() {
            return Err(ff("M-BB-25-1@wire", format!("{errs:?}")));
        }
        if ctx.state.pods == 0 && !app.mock.all_recorded_pids_dead() {
            return Err(ff("M-BB-25-1@zero-pods", "worker process still alive"));
        }
        if ctx.state.pods == 0 && rows == 0 {
            let locks = use_lock_files(&app.sb);
            if !locks.is_empty() {
                return Err(ff(
                    "M-BB-25-1@zero-pods",
                    format!("leftover .use lock files with empty ledger: {locks:?}"),
                ));
            }
        }
        let out = app
            .sb
            .ba(&["--session", "film", "farm", "status", "--provider", "lab"])
            .map_err(|e| ff("M-BB-25-1@status", format!("{e:#}")))?;
        out.expect_ok("M-BB-25-1@status")?;
        let status = out
            .json()
            .map_err(|e| ff("M-BB-25-1@status", e.to_string()))?;
        let status_rows = status["instances"]
            .as_array()
            .and_then(|a| u32::try_from(a.len()).ok())
            .unwrap_or(u32::MAX);
        if status_rows != ctx.state.pods
            || status["spent_micro"].as_u64() != Some(spent)
        {
            return Err(ff(
                "M-BB-25-1@status",
                format!("status projection mismatch: {status}"),
            ));
        }
        Ok(())
    }

    fn finish(&self, app: &mut PoolApp, ctx: &mut Ctx<PoolState>) -> Result<(), Failure> {
        if ctx.state.pods > 0 {
            let _ = app
                .sb
                .ba(&["--session", "film", "farm", "down", "--provider", "lab"]);
            ctx.state.pods = 0;
        }
        Ok(())
    }
}
