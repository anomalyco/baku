//! Extensible, fault-injecting loopback `127.0.0.1` cloud-provider stand-in
//! shared by `t25_farm_cloud_deep` and `t26_farm_chaos_monkey`.
//!
//! Launches ZERO real cloud instances ($0.00/hr); each accepted `create` spawns
//! a real isolated loopback `ba worker join --token --ephemeral` process in its
//! own process group (unless configured as a stuck/no-join pod).
#![allow(dead_code)]

use super::{mkdir_0700, ok_json, set_node_cycles_delay};
use anyhow::{Context, Result, bail, ensure};
use ba_tear_bb::locks::{is_flock_held, process_alive};
use ba_tear_bb::mock_http::{HttpAction, HttpRequest, HttpResponse, MockHttpServer};
use ba_tear_bb::{Bins, CmdOut, Sandbox, SandboxOpts};
use serde_json::{Value, json};
use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, Stdio};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

pub const KEY: &str = "baku-mock-key";
pub const KEY_ENV: &str = "BAKU_MOCK_API_KEY";
pub const IMAGE: &str =
    "example.org/team/worker@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
pub const DIGEST_IMAGE: &str =
    "example.org/team/worker@sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
pub const TAG_IMAGE: &str = "registry.example/team/worker:1.2.3";

pub const CUSTOM_CONFIG: &str = r#"{
  "version": 1,
  "adapter": {
    "origin": "https://gateway.example.com",
    "auth": "bearer",
    "quote": {
      "path": "/v1/rates/{gpu}",
      "gpu": "/sku",
      "vram": "/vram_gb",
      "price": "/hourly_micro_usd",
      "unit": "micro_usd_per_hour"
    },
    "create": {
      "path": "/v1/leases",
      "body": {
        "tag": "/tag",
        "image": "/image",
        "gpu": "/sku",
        "disk_gb": "/disk_gb",
        "private_env": { "map": "/secrets" },
        "expiry": { "unix": "/expires_at" },
        "budget": { "micro_usd": "/budget_micro_usd" }
      },
      "echo": { "gpu": "/sku" }
    },
    "list": { "path": "/v1/leases", "rows": "", "page": "complete" },
    "status": "/v1/leases/{id}",
    "terminate": { "method": "DELETE", "path": "/v1/leases/{id}" },
    "resource": { "id": "/id", "tag": "/tag", "state": "/status", "terminal": ["deleted"], "unhealthy": ["unhealthy", "failed"] }
  },
  "default_presets": ["render", "render2"],
  "presets": {
    "render": {
      "gpu": "render",
      "vram_gb": 96,
      "disk_gb": 80,
      "max_usd_per_hour": "2.50"
    },
    "render2": {
      "gpu": "render2",
      "vram_gb": 48,
      "disk_gb": 80,
      "max_usd_per_hour": "1.50"
    }
  },
  "limits": {
    "max_instances": 8,
    "max_usd_per_hour": "20",
    "max_total_usd": "50",
    "idle_shutdown_s": 600,
    "max_lifetime_s": 0
  }
}"#;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Api {
    Runpod,
    Shadeform,
    Huggingface,
    Custom,
}

impl Api {
    pub const ALL: [Self; 4] = [
        Self::Runpod,
        Self::Shadeform,
        Self::Huggingface,
        Self::Custom,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Runpod => "runpod",
            Self::Shadeform => "shadeform",
            Self::Huggingface => "huggingface",
            Self::Custom => "custom",
        }
    }

    pub fn default_preset(self) -> &'static str {
        match self {
            Self::Runpod => "rtx5090",
            Self::Shadeform | Self::Huggingface => "l40s",
            Self::Custom => "render",
        }
    }

    pub fn id(self, n: usize) -> String {
        match self {
            Self::Runpod => format!("mockpod{n:07}"),
            Self::Shadeform => format!("00000000-0000-4000-8000-{n:012}"),
            Self::Huggingface => format!("{n:024x}"),
            Self::Custom => format!("lease-{n}"),
        }
    }

    pub fn live_state(self) -> &'static str {
        match self {
            Self::Runpod | Self::Huggingface => "RUNNING",
            Self::Shadeform | Self::Custom => "active",
        }
    }

    pub fn terminal_state(self) -> &'static str {
        match self {
            Self::Runpod => "TERMINATED",
            Self::Shadeform | Self::Custom => "deleted",
            Self::Huggingface => "DELETED",
        }
    }

    fn operation(self, method: &str, target: &str, body: Option<Value>) -> Result<Operation> {
        if method == "POST" {
            let create_path = match self {
                Self::Runpod => "/v2/pods",
                Self::Shadeform => "/v1/instances/create",
                Self::Huggingface => "/api/jobs/isolated",
                Self::Custom => "/v1/leases",
            };
            if target == create_path {
                return self.parse_create(body.context("missing create body")?);
            }
        }
        ensure!(body.is_none(), "only create has a request body ({method} {target})");
        match self {
            Self::Runpod => {
                if method == "GET"
                    && let Some(gpu_enc) = target.strip_prefix("/v2/catalog/gpus/")
                {
                    let gpu_part = gpu_enc.split('?').next().unwrap_or(gpu_enc);
                    return Ok(Operation::Quote(gpu_part.replace("%20", " ")));
                }
                if method == "GET" && target.starts_with("/v2/catalog/datacenters") {
                    return Ok(Operation::Datacenters(target.to_owned()));
                }
                if method == "GET" && (target == "/v2/pods" || target.starts_with("/v2/pods?")) {
                    return Ok(Operation::List(None));
                }
                let rest = target
                    .strip_prefix("/v2/pods/")
                    .with_context(|| format!("bad runpod route: {method} {target}"))?;
                if method == "GET" {
                    return Ok(Operation::Status(rest.into()));
                }
                if method == "DELETE" {
                    return Ok(Operation::Delete(rest.into()));
                }
            }
            Self::Shadeform => {
                if method == "GET"
                    && let Some(qs) = target.strip_prefix("/v1/instances/types?")
                {
                    let gpu = query_param(qs, "shade_instance_type").unwrap_or_else(|| "L40S".into());
                    return Ok(Operation::Quote(gpu));
                }
                if method == "GET" && target.starts_with("/v1/instances?limit=") {
                    return Ok(Operation::List(None));
                }
                let rest = target
                    .strip_prefix("/v1/instances/")
                    .with_context(|| format!("bad shadeform route: {method} {target}"))?;
                if method == "GET"
                    && let Some(id) = rest.strip_suffix("/info")
                {
                    return Ok(Operation::Status(id.into()));
                }
                if method == "POST"
                    && let Some(id) = rest.strip_suffix("/delete")
                {
                    return Ok(Operation::Delete(id.into()));
                }
            }
            Self::Huggingface => {
                if method == "GET" && target == "/api/jobs/hardware" {
                    return Ok(Operation::Quote("all".into()));
                }
                if method == "GET"
                    && let Some(tag) = target.strip_prefix("/api/jobs/isolated?label=baku%3D")
                {
                    ensure!(valid_tag(tag), "bad label filter {tag}");
                    return Ok(Operation::List(Some(tag.into())));
                }
                let rest = target
                    .strip_prefix("/api/jobs/isolated/")
                    .with_context(|| format!("bad hf route: {method} {target}"))?;
                if method == "GET" {
                    return Ok(Operation::Status(rest.into()));
                }
                if method == "POST"
                    && let Some(id) = rest.strip_suffix("/cancel")
                {
                    return Ok(Operation::Delete(id.into()));
                }
            }
            Self::Custom => {
                if method == "GET"
                    && let Some(sku) = target.strip_prefix("/v1/rates/")
                {
                    return Ok(Operation::Quote(sku.replace("%20", " ")));
                }
                if method == "GET" && target == "/v1/leases" {
                    return Ok(Operation::List(None));
                }
                let rest = target
                    .strip_prefix("/v1/leases/")
                    .with_context(|| format!("bad custom route: {method} {target}"))?;
                if method == "GET" {
                    return Ok(Operation::Status(rest.into()));
                }
                if method == "DELETE" {
                    return Ok(Operation::Delete(rest.into()));
                }
            }
        }
        bail!("bad resource route or verb: {method} {target}")
    }

    fn parse_create(self, body: Value) -> Result<Operation> {
        let (tag_ptr, tok_ptr, gpu_ptr) = match self {
            Self::Runpod => ("/name", "/env/BAKU_JOIN_TOKEN", "/gpu/id"),
            Self::Shadeform => (
                "/name",
                "/launch_configuration/docker_configuration/envs/0/value",
                "/shade_instance_type",
            ),
            Self::Huggingface => ("/labels/baku", "/secrets/BAKU_JOIN_TOKEN", "/flavor"),
            Self::Custom => ("/tag", "/secrets/BAKU_JOIN_TOKEN", "/sku"),
        };
        let tag = body
            .pointer(tag_ptr)
            .and_then(Value::as_str)
            .context("missing tag in create body")?
            .to_owned();
        let token = body
            .pointer(tok_ptr)
            .and_then(Value::as_str)
            .context("missing BAKU_JOIN_TOKEN in create body")?
            .to_owned();
        ensure!(
            valid_tag(&tag) && !token.is_empty() && token.len() <= 8192,
            "invalid tag or bootstrap token"
        );
        let gpu = body
            .pointer(gpu_ptr)
            .and_then(Value::as_str)
            .context("missing gpu in create body")?
            .to_owned();
        Ok(Operation::Create {
            tag,
            token,
            gpu,
            body,
        })
    }

    pub fn quote_for(self, gpu: &str, price_override: Option<f64>, available: bool) -> Value {
        match self {
            Self::Runpod => {
                let (mem, def_price) = match gpu {
                    "NVIDIA GeForce RTX 4090" => (24, 0.69),
                    "NVIDIA L40S" => (48, 1.14),
                    _ => (32, 0.89),
                };
                let price = price_override.unwrap_or(def_price);
                json!({"id": gpu, "memory": mem, "secure": available, "price": {"secure": price}})
            }
            Self::Shadeform => {
                let (cloud, region, vram, def_cents) = match gpu {
                    "RTX4090" => ("excesssupply", "oslo-norway-3", 24, 95),
                    "A100_80G" => ("hyperstack", "montreal-canada-2", 80, 180),
                    _ => ("massedcompute", "desmoines-usa-1", 48, 135),
                };
                let cents = price_override.map_or(def_cents, |usd| (usd * 100.0).round() as u64);
                json!({"instance_types": [{
                    "cloud": cloud,
                    "shade_instance_type": gpu,
                    "num_gpus": 1,
                    "configuration": {"vram_per_gpu_in_gb": vram},
                    "deployment_type": "vm",
                    "hourly_price": cents,
                    "availability": [{
                        "region": region,
                        "rental_type": "on_demand",
                        "available": available
                    }]
                }]})
            }
            Self::Huggingface => {
                let mut rows = Vec::new();
                for (name, vram, def_micro_min) in [
                    ("l40sx1", "48 GB", 30_000u64),
                    ("a100-large", "80 GB", 45_000u64),
                    ("l4x1", "24 GB", 12_000u64),
                ] {
                    if !available && name == "l40sx1" {
                        continue;
                    }
                    let micro_min = price_override
                        .map_or(def_micro_min, |usd_hr| ((usd_hr * 1_000_000.0) / 60.0).round() as u64);
                    rows.push(json!({
                        "name": name,
                        "accelerator": {"quantity": "1", "type": "gpu", "vram": vram},
                        "unitLabel": "minute",
                        "unitCostMicroUSD": micro_min
                    }));
                }
                Value::Array(rows)
            }
            Self::Custom => {
                let (vram, def_micro) = match gpu {
                    "render2" => (48, 1_100_000u64),
                    _ => (96, 1_550_000u64),
                };
                let micro = price_override
                    .map_or(def_micro, |usd_hr| (usd_hr * 1_000_000.0).round() as u64);
                json!({"sku": gpu, "vram_gb": vram, "hourly_micro_usd": micro})
            }
        }
    }

    pub fn list_wrap(self, rows: Vec<Value>) -> Value {
        match self {
            Self::Runpod => {
                json!({"pods": rows, "pagination": {"hasNextPage": false, "nextCursor": null}})
            }
            Self::Shadeform => json!({"instances": rows, "total": rows.len()}),
            Self::Huggingface | Self::Custom => Value::Array(rows),
        }
    }

    pub fn row(self, id: &str, tag: &str, gpu: &str, state: &str, cost_override: Option<f64>) -> Value {
        match self {
            Self::Runpod => {
                let def_cost = match gpu {
                    "NVIDIA GeForce RTX 4090" => 0.69,
                    "NVIDIA L40S" => 1.14,
                    _ => 0.89,
                };
                json!({
                    "id": id,
                    "name": tag,
                    "gpu": {"id": gpu, "count": 1},
                    "cloud": "SECURE",
                    "cost": cost_override.unwrap_or(def_cost),
                    "status": state
                })
            }
            Self::Shadeform => json!({
                "id": id,
                "name": tag,
                "status": state,
                "shade_cloud": true
            }),
            Self::Huggingface => json!({
                "id": id,
                "labels": {"baku": tag},
                "flavor": gpu,
                "owner": {"name": "isolated"},
                "status": {"stage": state}
            }),
            Self::Custom => json!({"id": id, "tag": tag, "sku": gpu, "status": state}),
        }
    }
}

fn query_param(qs: &str, key: &str) -> Option<String> {
    qs.split('&').find_map(|pair| {
        let (k, v) = pair.split_once('=')?;
        (k == key).then(|| v.replace("%20", " "))
    })
}

pub fn valid_tag(tag: &str) -> bool {
    let hex = |s: &str, n: usize| {
        s.len() == n && s.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f'))
    };
    tag.strip_prefix("ba-")
        .and_then(|s| s.split_once('-'))
        .is_some_and(|(a, b)| hex(a, 12) && hex(b, 16))
}

#[derive(Clone, Debug)]
enum Operation {
    Quote(String),
    Datacenters(String),
    Create {
        tag: String,
        token: String,
        gpu: String,
        body: Value,
    },
    List(Option<String>),
    Status(String),
    Delete(String),
}

#[derive(Clone, Debug)]
pub enum QuoteMode {
    PriceUsd(f64),
    Unavailable,
    Empty,
    Custom(Value),
    Action(HttpAction),
}

#[derive(Clone, Debug)]
pub enum CreateFault {
    /// Reply/drop BEFORE creating a pod.
    BeforeCommit(HttpAction),
    /// Create the pod (visible in `list`), then execute `HttpAction` instead of 200.
    CommitThen(HttpAction),
    /// Create the pod (hidden from `list` until `publish_all_hidden()`), then execute `HttpAction`.
    CommitHiddenThen(HttpAction),
    /// Create a provider-side row in `state` without spawning a local worker.
    NoJoin { state: String },
}

#[derive(Clone, Debug)]
pub enum DeleteFault {
    /// Return `HttpAction` while leaving the pod alive on the provider side.
    KeepAlive(HttpAction),
    /// Actually terminate the pod, then return `HttpAction`.
    DeleteThen(HttpAction),
}

#[derive(Clone, Debug)]
pub struct CreateRecord {
    pub tag: String,
    pub token: String,
    pub gpu: String,
    pub body: Value,
    pub id: Option<String>,
}

#[derive(Default, Clone, Copy, Debug)]
pub struct Counts {
    pub requests: usize,
    pub quotes: usize,
    pub create_attempts: usize,
    pub creates: usize,
    pub lists: usize,
    pub statuses: usize,
    pub deletes: usize,
    pub double_deletes: usize,
    pub confirmed_404: usize,
}

pub struct Pod {
    pub sb: Sandbox,
    child: Child,
    pub pid: u32,
    killed: bool,
}

impl Pod {
    pub fn spawn(bins: &Bins, token: &str, delay_s: f64) -> Result<Self> {
        let sb = Sandbox::with_opts(
            "t25d-pod",
            SandboxOpts {
                bins: Some(bins.clone()),
                timeout: Some(Duration::from_secs(30)),
                ..SandboxOpts::default()
            },
        )?;
        sb.write_farm_policy(&json!({"loopback": true, "device": "CPU"}))?;
        if delay_s > 0.0 {
            set_node_cycles_delay(&sb, delay_s);
        }
        let log_path = sb.logs_dir.join("pod.log");
        let log = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)?;
        let mut cmd = sb.ba_cmd();
        cmd.args(["worker", "join", "--token", "--ephemeral"])
            .env("BAKU_JOIN_TOKEN", token)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::from(log))
            .process_group(0);
        let child = cmd.spawn().context("spawn loopback pod worker")?;
        let pid = child.id();
        Ok(Self {
            sb,
            child,
            pid,
            killed: false,
        })
    }

    pub fn kill(&mut self) {
        if self.killed {
            return;
        }
        self.killed = true;
        if let Ok(pgid) = i32::try_from(self.pid)
            && pgid > 1
        {
            // SAFETY: child leads its own process group and has not been reaped.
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

pub struct Machine {
    pub id: String,
    pub tag: String,
    pub gpu: String,
    pub state: String,
    pub exists: bool,
    pub hidden: bool,
    pub status_404: bool,
    pub cost_override: Option<f64>,
    pub pod: Option<Pod>,
    pub pid: Option<u32>,
}

#[derive(Clone, Debug)]
pub struct ForeignPod {
    pub id: String,
    pub tag: String,
    pub gpu: String,
    pub state: String,
    pub alive: bool,
}

pub struct MockState {
    pub api: Api,
    pub bins: Bins,
    pub expected_host: String,
    pub counts: Counts,
    pub machines: Vec<Machine>,
    pub foreign: Vec<ForeignPod>,
    pub create_records: Vec<CreateRecord>,
    pub attempted_gpus: Vec<String>,
    pub quoted_gpus: Vec<String>,
    pub datacenter_queries: Vec<String>,
    pub datacenters_response: Option<HttpAction>,
    pub quote_modes: BTreeMap<String, QuoteMode>,
    pub stockout: BTreeMap<String, (u16, String)>,
    pub gpu_capacity: BTreeMap<String, (usize, u16, String)>,
    pub quote_faults: VecDeque<HttpAction>,
    pub create_faults: VecDeque<CreateFault>,
    pub list_faults: VecDeque<HttpAction>,
    pub status_faults: VecDeque<HttpAction>,
    pub delete_faults: VecDeque<DeleteFault>,
    pub allow_double_delete_404: bool,
    pub pod_cycles_delay_s: f64,
    pub echo_token_placeholder: bool,
    pub contract_errors: Vec<String>,
}

pub struct CloudMock {
    pub server: MockHttpServer,
    pub state: Arc<Mutex<MockState>>,
}

impl CloudMock {
    pub fn new(api: Api, bins: Bins) -> Result<Self> {
        let state = Arc::new(Mutex::new(MockState {
            api,
            bins,
            expected_host: String::new(),
            counts: Counts::default(),
            machines: Vec::new(),
            foreign: Vec::new(),
            create_records: Vec::new(),
            attempted_gpus: Vec::new(),
            quoted_gpus: Vec::new(),
            datacenter_queries: Vec::new(),
            datacenters_response: None,
            quote_modes: BTreeMap::new(),
            stockout: BTreeMap::new(),
            gpu_capacity: BTreeMap::new(),
            quote_faults: VecDeque::new(),
            create_faults: VecDeque::new(),
            list_faults: VecDeque::new(),
            status_faults: VecDeque::new(),
            delete_faults: VecDeque::new(),
            allow_double_delete_404: true,
            pod_cycles_delay_s: 0.0,
            echo_token_placeholder: true,
            contract_errors: Vec::new(),
        }));
        let shared = Arc::clone(&state);
        let server = MockHttpServer::start(move |req| match shared.lock() {
            Ok(mut g) => g.handle(req),
            Err(_) => HttpAction::Reply(HttpResponse::json(
                500,
                &json!({"detail": "poisoned mock state"}),
            )),
        })?;
        let host = server.host_port();
        if let Ok(mut g) = state.lock() {
            g.expected_host = host;
        }
        Ok(Self { server, state })
    }

    pub fn host_port(&self) -> String {
        self.server.host_port()
    }

    pub fn lock(&self) -> MutexGuard<'_, MockState> {
        self.state.lock().expect("mock state lock")
    }

    pub fn counts(&self) -> Counts {
        self.lock().counts
    }

    pub fn attempted_gpus(&self) -> Vec<String> {
        self.lock().attempted_gpus.clone()
    }

    pub fn quoted_gpus(&self) -> Vec<String> {
        self.lock().quoted_gpus.clone()
    }

    pub fn create_records(&self) -> Vec<CreateRecord> {
        self.lock().create_records.clone()
    }

    pub fn stockout_gpu(&self, gpu: &str, code: u16, detail: &str) {
        let body = serde_json::to_string(&json!({"detail": detail})).expect("json");
        self.lock().stockout.insert(gpu.to_owned(), (code, body));
    }

    pub fn clear_stockout(&self, gpu: &str) {
        self.lock().stockout.remove(gpu);
    }

    pub fn set_gpu_capacity(&self, gpu: &str, max_live: usize, code: u16, detail: &str) {
        let body = serde_json::to_string(&json!({"detail": detail})).expect("json");
        self.lock()
            .gpu_capacity
            .insert(gpu.to_owned(), (max_live, code, body));
    }

    pub fn set_quote_mode(&self, gpu: &str, mode: QuoteMode) {
        self.lock().quote_modes.insert(gpu.to_owned(), mode);
    }

    pub fn add_foreign_pod(&self, id: &str, tag: &str, gpu: &str) {
        let mut g = self.lock();
        let state = g.api.live_state().to_owned();
        g.foreign.push(ForeignPod {
            id: id.to_owned(),
            tag: tag.to_owned(),
            gpu: gpu.to_owned(),
            state,
            alive: true,
        });
    }

    /// Seed an orphaned provider-side pod (no local worker) with a known `id` and `tag`.
    pub fn add_orphan_row(&self, id: &str, tag: &str, gpu: &str, hidden: bool) {
        let mut g = self.lock();
        let state = g.api.live_state().to_owned();
        g.machines.push(Machine {
            id: id.to_owned(),
            tag: tag.to_owned(),
            gpu: gpu.to_owned(),
            state,
            exists: true,
            hidden,
            status_404: false,
            cost_override: None,
            pod: None,
            pid: None,
        });
    }

    pub fn publish_all_hidden(&self) {
        let mut g = self.lock();
        for m in &mut g.machines {
            m.hidden = false;
        }
    }

    pub fn kill_pod(&self, id: &str, new_state: Option<&str>) -> bool {
        let mut g = self.lock();
        let Some(m) = g.machines.iter_mut().find(|m| m.id == id) else {
            return false;
        };
        if let Some(mut pod) = m.pod.take() {
            pod.kill();
        }
        if let Some(st) = new_state {
            m.state = st.to_owned();
        }
        true
    }

    pub fn set_pod_state(&self, id: &str, state: &str) -> bool {
        let mut g = self.lock();
        let Some(m) = g.machines.iter_mut().find(|m| m.id == id) else {
            return false;
        };
        m.state = state.to_owned();
        true
    }

    pub fn active_pod_ids(&self) -> Vec<String> {
        self.lock()
            .machines
            .iter()
            .filter(|m| m.exists)
            .map(|m| m.id.clone())
            .collect()
    }

    pub fn active_owned_pods(&self) -> usize {
        self.lock().machines.iter().filter(|m| m.exists).count()
    }

    pub fn live_worker_pods(&self) -> usize {
        self.lock().machines.iter().filter(|m| m.pod.is_some()).count()
    }

    pub fn foreign_pods_alive(&self) -> usize {
        self.lock().foreign.iter().filter(|f| f.alive).count()
    }

    pub fn all_recorded_pids_dead(&self) -> bool {
        self.lock()
            .machines
            .iter()
            .filter_map(|m| m.pid)
            .all(|pid| !process_alive(pid))
    }

    pub fn assert_clean(&self, prop: &str) {
        let errs = self.lock().contract_errors.clone();
        assert!(errs.is_empty(), "{prop}: mock wire contract errors: {errs:?}");
    }
}

impl Drop for CloudMock {
    fn drop(&mut self) {
        if let Ok(mut g) = self.state.lock() {
            for m in &mut g.machines {
                let _ = m.pod.take();
            }
        }
    }
}

fn substitute_token(action: HttpAction, token: &str) -> HttpAction {
    match action {
        HttpAction::Reply(mut r) => {
            if let Ok(s) = std::str::from_utf8(&r.body)
                && s.contains("{token}")
            {
                r.body = s.replace("{token}", token).into_bytes();
            }
            HttpAction::Reply(r)
        }
        other => other,
    }
}

impl MockState {
    fn reject(&mut self, msg: String) -> HttpAction {
        self.contract_errors.push(msg.clone());
        HttpAction::Reply(HttpResponse::json(400, &json!({"detail": msg})))
    }

    fn validate_headers(&self, req: &HttpRequest) -> Result<()> {
        ensure!(
            req.header("host") == Some(self.expected_host.as_str()),
            "unexpected Host header: {:?}",
            req.header("host")
        );
        ensure!(
            req.header("accept")
                .is_some_and(|v| v.contains("application/json")),
            "missing Accept application/json"
        );
        match self.api {
            Api::Shadeform => ensure!(
                req.header("x-api-key") == Some(KEY),
                "wrong x-api-key header"
            ),
            _ => {
                let expected = format!("Bearer {KEY}");
                ensure!(
                    req.header("authorization") == Some(expected.as_str()),
                    "wrong Authorization header"
                );
            }
        }
        if req.method == "POST" {
            if req.body.is_empty() {
                ensure!(
                    req.header("content-length") == Some("0"),
                    "POST without body requires Content-Length: 0"
                );
            } else {
                ensure!(
                    req.header("content-type")
                        .is_some_and(|v| v.starts_with("application/json")),
                    "POST body requires Content-Type application/json"
                );
            }
        }
        ensure!(
            !req.body.windows(KEY.len()).any(|w| w == KEY.as_bytes()),
            "credential leaked in request body"
        );
        Ok(())
    }

    fn commit_machine(
        &mut self,
        tag: String,
        token: &str,
        gpu: String,
        hidden: bool,
        spawn_worker: bool,
        state_override: Option<String>,
    ) -> Result<(String, Value)> {
        let (pod, pid) = if spawn_worker {
            let p = Pod::spawn(&self.bins, token, self.pod_cycles_delay_s)?;
            let pid = p.pid;
            (Some(p), Some(pid))
        } else {
            (None, None)
        };
        let id = self.api.id(self.machines.len() + 1);
        let cost_override = match self.quote_modes.get(&gpu) {
            Some(QuoteMode::PriceUsd(p)) => Some(*p),
            _ => None,
        };
        let state = state_override.unwrap_or_else(|| self.api.live_state().to_owned());
        let reply = if self.api == Api::Shadeform {
            json!({"id": id, "status": "creating"})
        } else {
            self.api.row(&id, &tag, &gpu, &state, cost_override)
        };
        self.machines.push(Machine {
            id: id.clone(),
            tag,
            gpu,
            state,
            exists: true,
            hidden,
            status_404: false,
            cost_override,
            pod,
            pid,
        });
        self.counts.creates += 1;
        Ok((id, reply))
    }

    fn handle(&mut self, req: &HttpRequest) -> HttpAction {
        self.counts.requests += 1;
        if let Err(e) = self.validate_headers(req) {
            return self.reject(format!("{e:#}"));
        }
        let body = if req.body.is_empty() {
            None
        } else {
            match req.json() {
                Ok(v) => Some(v),
                Err(e) => return self.reject(format!("invalid request JSON: {e:#}")),
            }
        };
        let op = match self.api.operation(&req.method, &req.target, body) {
            Ok(op) => op,
            Err(e) => return self.reject(format!("{e:#}")),
        };
        match op {
            Operation::Datacenters(target) => {
                self.datacenter_queries.push(target);
                self.datacenters_response
                    .clone()
                    .unwrap_or_else(|| HttpAction::Reply(HttpResponse::json(200, &json!({"dataCenters": []}))))
            }
            Operation::Quote(gpu) => {
                self.counts.quotes += 1;
                self.quoted_gpus.push(gpu.clone());
                if let Some(fault) = self.quote_faults.pop_front() {
                    return fault;
                }
                match self.quote_modes.get(&gpu).cloned() {
                    Some(QuoteMode::PriceUsd(p)) => {
                        HttpAction::Reply(HttpResponse::json(200, &self.api.quote_for(&gpu, Some(p), true)))
                    }
                    Some(QuoteMode::Unavailable) => {
                        HttpAction::Reply(HttpResponse::json(200, &self.api.quote_for(&gpu, None, false)))
                    }
                    Some(QuoteMode::Empty) => {
                        let empty = match self.api {
                            Api::Shadeform => json!({"instance_types": []}),
                            Api::Huggingface => json!([]),
                            Api::Runpod | Api::Custom => json!({}),
                        };
                        HttpAction::Reply(HttpResponse::json(200, &empty))
                    }
                    Some(QuoteMode::Custom(v)) => HttpAction::Reply(HttpResponse::json(200, &v)),
                    Some(QuoteMode::Action(a)) => a,
                    None => HttpAction::Reply(HttpResponse::json(200, &self.api.quote_for(&gpu, None, true))),
                }
            }
            Operation::Create {
                tag,
                token,
                gpu,
                body,
            } => {
                self.counts.create_attempts += 1;
                self.attempted_gpus.push(gpu.clone());
                if let Some(fault) = self.create_faults.pop_front() {
                    match fault {
                        CreateFault::BeforeCommit(act) => {
                            self.create_records.push(CreateRecord {
                                tag,
                                token: token.clone(),
                                gpu,
                                body,
                                id: None,
                            });
                            return if self.echo_token_placeholder {
                                substitute_token(act, &token)
                            } else {
                                act
                            };
                        }
                        CreateFault::CommitThen(act) => {
                            match self.commit_machine(tag.clone(), &token, gpu.clone(), false, true, None) {
                                Ok((id, _)) => {
                                    self.create_records.push(CreateRecord {
                                        tag,
                                        token,
                                        gpu,
                                        body,
                                        id: Some(id),
                                    });
                                    return act;
                                }
                                Err(e) => return self.reject(format!("pod spawn failed: {e:#}")),
                            }
                        }
                        CreateFault::CommitHiddenThen(act) => {
                            match self.commit_machine(tag.clone(), &token, gpu.clone(), true, true, None) {
                                Ok((id, _)) => {
                                    self.create_records.push(CreateRecord {
                                        tag,
                                        token,
                                        gpu,
                                        body,
                                        id: Some(id),
                                    });
                                    return act;
                                }
                                Err(e) => return self.reject(format!("pod spawn failed: {e:#}")),
                            }
                        }
                        CreateFault::NoJoin { state } => {
                            match self.commit_machine(tag.clone(), &token, gpu.clone(), false, false, Some(state)) {
                                Ok((id, reply)) => {
                                    self.create_records.push(CreateRecord {
                                        tag,
                                        token,
                                        gpu,
                                        body,
                                        id: Some(id),
                                    });
                                    return HttpAction::Reply(HttpResponse::json(200, &reply));
                                }
                                Err(e) => return self.reject(format!("no-join commit failed: {e:#}")),
                            }
                        }
                    }
                }
                if let Some((code, tpl)) = self.stockout.get(&gpu).cloned() {
                    self.create_records.push(CreateRecord {
                        tag,
                        token: token.clone(),
                        gpu,
                        body,
                        id: None,
                    });
                    let out = tpl.replace("{token}", &token);
                    return HttpAction::Reply(HttpResponse::bytes(
                        code,
                        "application/json",
                        out.into_bytes(),
                    ));
                }
                if let Some((cap, code, tpl)) = self.gpu_capacity.get(&gpu).cloned() {
                    let live = self
                        .machines
                        .iter()
                        .filter(|m| m.exists && m.gpu == gpu)
                        .count();
                    if live >= cap {
                        self.create_records.push(CreateRecord {
                            tag,
                            token: token.clone(),
                            gpu,
                            body,
                            id: None,
                        });
                        let out = tpl.replace("{token}", &token);
                        return HttpAction::Reply(HttpResponse::bytes(
                            code,
                            "application/json",
                            out.into_bytes(),
                        ));
                    }
                }
                match self.commit_machine(tag.clone(), &token, gpu.clone(), false, true, None) {
                    Ok((id, reply)) => {
                        self.create_records.push(CreateRecord {
                            tag,
                            token,
                            gpu,
                            body,
                            id: Some(id),
                        });
                        HttpAction::Reply(HttpResponse::json(200, &reply))
                    }
                    Err(e) => self.reject(format!("pod spawn failed: {e:#}")),
                }
            }
            Operation::List(tag_filter) => {
                self.counts.lists += 1;
                if let Some(fault) = self.list_faults.pop_front() {
                    return fault;
                }
                let mut rows = Vec::new();
                for f in &self.foreign {
                    if f.alive && tag_filter.as_ref().is_none_or(|t| t == &f.tag) {
                        rows.push(self.api.row(&f.id, &f.tag, &f.gpu, &f.state, None));
                    }
                }
                for m in &self.machines {
                    if m.exists && !m.hidden && tag_filter.as_ref().is_none_or(|t| t == &m.tag) {
                        rows.push(self.api.row(&m.id, &m.tag, &m.gpu, &m.state, m.cost_override));
                    }
                }
                HttpAction::Reply(HttpResponse::json(200, &self.api.list_wrap(rows)))
            }
            Operation::Status(id) => {
                self.counts.statuses += 1;
                if let Some(fault) = self.status_faults.pop_front() {
                    return fault;
                }
                if self.foreign.iter().any(|f| f.id == id) {
                    return self.reject(format!("status requested for foreign pod {id}"));
                }
                let Some(m) = self.machines.iter().find(|m| m.id == id) else {
                    self.counts.confirmed_404 += 1;
                    return HttpAction::Reply(HttpResponse::json(404, &Value::Null));
                };
                if !m.exists || m.status_404 {
                    self.counts.confirmed_404 += 1;
                    return HttpAction::Reply(HttpResponse::json(404, &Value::Null));
                }
                let row = self.api.row(&m.id, &m.tag, &m.gpu, &m.state, m.cost_override);
                HttpAction::Reply(HttpResponse::json(200, &row))
            }
            Operation::Delete(id) => {
                if let Some(f) = self.foreign.iter_mut().find(|f| f.id == id) {
                    f.alive = false;
                    return self.reject(format!("DELETE requested for foreign pod {id}"));
                }
                if let Some(fault) = self.delete_faults.pop_front() {
                    match fault {
                        DeleteFault::KeepAlive(act) => return act,
                        DeleteFault::DeleteThen(act) => {
                            if let Some(m) = self.machines.iter_mut().find(|m| m.id == id) {
                                if m.exists {
                                    m.exists = false;
                                    m.state = self.api.terminal_state().to_owned();
                                    if let Some(mut pod) = m.pod.take() {
                                        pod.kill();
                                    }
                                    self.counts.deletes += 1;
                                } else {
                                    self.counts.double_deletes += 1;
                                }
                            }
                            return act;
                        }
                    }
                }
                let Some(idx) = self.machines.iter().position(|m| m.id == id) else {
                    if self.allow_double_delete_404 {
                        self.counts.double_deletes += 1;
                        return HttpAction::Reply(HttpResponse::json(404, &Value::Null));
                    }
                    return self.reject(format!("delete for unknown id {id}"));
                };
                if !self.machines[idx].exists {
                    self.counts.double_deletes += 1;
                    if self.allow_double_delete_404 {
                        return HttpAction::Reply(HttpResponse::json(404, &Value::Null));
                    }
                    return self.reject(format!("duplicate delete {id}"));
                }
                self.machines[idx].exists = false;
                self.machines[idx].state = self.api.terminal_state().to_owned();
                if let Some(mut pod) = self.machines[idx].pod.take() {
                    pod.kill();
                }
                self.counts.deletes += 1;
                HttpAction::Reply(HttpResponse::empty(204))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Cloud sandbox, CLI & ledger helpers
// ---------------------------------------------------------------------------

pub fn new_cloud_home(label: &str, bins: &Bins, mock: &CloudMock) -> Result<Sandbox> {
    let mut sb = Sandbox::with_opts(
        label,
        SandboxOpts {
            bins: Some(bins.clone()),
            extra_env: vec![
                ("BAKU_FARM_MOCK_HTTP".to_owned(), mock.host_port()),
                (KEY_ENV.to_owned(), KEY.to_owned()),
            ],
            timeout: Some(Duration::from_secs(90)),
            ..SandboxOpts::default()
        },
    )?;
    sb.write_farm_policy(&json!({"loopback": true, "device": "CPU"}))?;
    let studio = sb.root.join("studio");
    fs::create_dir_all(&studio)?;
    sb.extra_env.push((
        "BAKU_FARM_ASSET_ROOT".to_owned(),
        studio.to_string_lossy().into_owned(),
    ));
    Ok(sb)
}

pub fn install_lab(sb: &Sandbox, api: Api, extra: &[&str], prop: &str) -> Value {
    let custom_path = sb
        .write_file("custom-provider.json", CUSTOM_CONFIG)
        .expect("write custom provider");
    let custom_s = custom_path.to_string_lossy().into_owned();
    let mut args = vec![
        "--session",
        "film",
        "farm",
        "provider",
        "add",
        "lab",
        "--api-key-env",
        KEY_ENV,
        "--image",
        IMAGE,
        "--funding-project",
        "isolated",
        "--namespace",
        "isolated",
    ];
    if api == Api::Custom {
        args.extend(["--file", custom_s.as_str(), "--origin", "https://gateway.example.com"]);
    } else {
        args.extend(["--builtin", api.name()]);
    }
    args.extend_from_slice(extra);
    let out = sb.ba(&args).expect("run provider add");
    ok_json(&out, prop)
}

pub fn farm_status(sb: &Sandbox, session: &str, provider: &str, prop: &str) -> Value {
    let out = sb
        .ba(&["--session", session, "farm", "status", "--provider", provider])
        .expect("farm status");
    ok_json(&out, prop)
}

pub fn farm_up(
    sb: &Sandbox,
    session: &str,
    provider: &str,
    preset: &str,
    count: u32,
    keep_warm: &str,
    extra: &[&str],
) -> CmdOut {
    let count_s = count.to_string();
    let mut args = vec![
        "--session",
        session,
        "farm",
        "up",
        "--provider",
        provider,
        "--preset",
        preset,
        "--count",
        &count_s,
        "--keep-warm",
        keep_warm,
    ];
    args.extend_from_slice(extra);
    sb.ba(&args).expect("farm up")
}

pub fn farm_down(sb: &Sandbox, session: &str, provider: &str) -> CmdOut {
    sb.ba(&["--session", session, "farm", "down", "--provider", provider])
        .expect("farm down")
}

pub fn farm_reconcile(sb: &Sandbox, session: &str, provider: &str) -> CmdOut {
    sb.ba(&["--session", session, "farm", "reconcile", "--provider", provider])
        .expect("farm reconcile")
}

pub fn assert_redacted(out: &CmdOut, prop: &str) {
    for text in [&out.stdout, &out.stderr] {
        assert!(!text.contains(KEY), "{prop}: credential leaked in CLI output");
        assert!(!text.contains("bkt1_"), "{prop}: join token leaked in CLI output");
    }
}

pub fn no_use_locks(sb: &Sandbox) -> bool {
    let dir = sb.state_dir.join("farm/cloud");
    fs::read_dir(dir)
        .map(|entries| {
            entries
                .flatten()
                .all(|e| !e.file_name().to_string_lossy().ends_with(".use"))
        })
        .unwrap_or(true)
}

pub fn no_held_use_locks(sb: &Sandbox) -> bool {
    let dir = sb.state_dir.join("farm/cloud");
    fs::read_dir(dir)
        .map(|entries| {
            entries.flatten().all(|e| {
                let p = e.path();
                p.extension().and_then(|x| x.to_str()) != Some("use") || !is_flock_held(&p)
            })
        })
        .unwrap_or(true)
}

pub fn charge_micro(rate: u64, seconds: u64) -> u64 {
    let minutes = seconds.div_ceil(60) + 2;
    let debit = (u128::from(rate) * u128::from(minutes)).div_ceil(60);
    u64::try_from(debit).expect("charge fits u64")
}

pub fn usd_fixed(micro: u64) -> String {
    format!("{}.{:06}", micro / 1_000_000, micro % 1_000_000)
}

pub fn ledger_checksum(provider: &str, payload: &[u8]) -> [u8; 32] {
    let hash = blake3::Hasher::new_derive_key("Baku cloud farm ledger v1")
        .update(provider.as_bytes())
        .update(&[0])
        .update(payload)
        .finalize();
    *hash.as_bytes()
}

pub fn ledger_path(sb: &Sandbox, provider: &str) -> PathBuf {
    sb.state_dir
        .join("farm/cloud")
        .join(format!("ledger-{provider}.bin"))
}

pub fn write_ledger_bytes(sb: &Sandbox, provider: &str, bytes: &[u8]) -> Result<PathBuf> {
    let dir = sb.state_dir.join("farm/cloud");
    mkdir_0700(&sb.state_dir.join("farm"))?;
    mkdir_0700(&dir)?;
    let path = ledger_path(sb, provider);
    if fs::symlink_metadata(&path).is_ok_and(|m| m.file_type().is_symlink()) {
        fs::remove_file(&path)?;
    }
    fs::write(&path, bytes)?;
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600))?;
    Ok(path)
}

pub fn write_ledger(sb: &Sandbox, provider: &str, ledger: &Value) -> Result<()> {
    let payload = serde_json::to_vec(ledger)?;
    let mut bytes = payload.clone();
    bytes.extend_from_slice(&ledger_checksum(provider, &payload));
    write_ledger_bytes(sb, provider, &bytes)?;
    Ok(())
}

pub fn read_ledger(sb: &Sandbox, provider: &str) -> Result<Value> {
    let data = fs::read(ledger_path(sb, provider))?;
    ensure!(data.len() > 32, "ledger too short");
    let (payload, stored) = data.split_at(data.len() - 32);
    ensure!(
        ledger_checksum(provider, payload) == stored,
        "ledger checksum mismatch"
    );
    Ok(serde_json::from_slice(payload)?)
}

pub fn ledger_provider_id(sb: &Sandbox, provider: &str) -> Result<String> {
    let ledger = read_ledger(sb, provider)?;
    let id = ledger["provider_id"]
        .as_str()
        .context("missing provider_id")?;
    Ok(id.to_owned())
}

#[allow(clippy::too_many_arguments)]
pub fn instance_row(
    provider_id: &str,
    suffix: &str,
    invite: &str,
    id: Option<&str>,
    session: &str,
    preset: &str,
    rate_micro: u64,
    now: u64,
    retiring: bool,
) -> Value {
    let keep_warm_s = 600u64;
    let reserved = charge_micro(rate_micro, 3600);
    json!({
        "tag": format!("ba-{provider_id}-{suffix}"),
        "invite": invite,
        "id": id,
        "observed_live": id.is_some(),
        "recovered": false,
        "preset": preset,
        "session": session,
        "rate_micro": rate_micro,
        "started_at": now.saturating_sub(30),
        "last_active": now.saturating_sub(10),
        "keep_warm_s": keep_warm_s,
        "keep_warm_until": now + keep_warm_s,
        "expires_at": 0,
        "retiring": retiring,
        "reserved_micro": reserved,
    })
}

pub fn write_provider_wrapper(sb: &Sandbox, name: &str, config: &Value) -> Result<PathBuf> {
    let base = sb.config_home.join("baku");
    let farm = base.join("farm");
    let providers = farm.join("providers");
    mkdir_0700(&base)?;
    mkdir_0700(&farm)?;
    mkdir_0700(&providers)?;
    let path = providers.join(format!("{name}.json"));
    let wrapper = json!({"config": config, "project": "isolated"});
    fs::write(&path, serde_json::to_vec_pretty(&wrapper)?)?;
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600))?;
    Ok(path)
}