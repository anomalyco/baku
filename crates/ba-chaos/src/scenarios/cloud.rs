//! Gated live-cloud F6 (warm reuse) and F4 (targeted pod loss) scenarios.
//! No provider is contacted until the private provider registration has hard caps
//! and a dry-run confirms those caps; cleanup is an RAII guard over down/reconcile
//! and an ownership-scoped provider pod audit.

use crate::{
    Harness,
    config::{Provider, Workload},
    scenarios::watch,
};
use anyhow::{Context, Result, ensure};
use ba_ui_rpc::binary::farm::Snapshot;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::Read,
    path::Path,
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

const MAX_OUTPUT: u64 = 4 * 1024 * 1024;

#[derive(Clone, Debug)]
struct Pod {
    id: String,
    name: String,
}

#[derive(Clone, Debug)]
struct OwnedRow {
    invite: String,
    id: Option<String>,
    tag: String,
}

#[derive(Clone, Debug)]
struct MappedPod {
    id: String,
    tag: String,
    invite: String,
}

fn valid_name(s: &str) -> bool {
    (1..=40).contains(&s.len())
        && s.starts_with(|c: char| c.is_ascii_lowercase())
        && s.bytes()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-')
}

fn validate_id(id: &str) -> Result<&str> {
    ensure!(
        (1..=128).contains(&id.len())
            && id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-'),
        "invalid provider resource ID"
    );
    Ok(id)
}

fn validate_tag(tag: &str) -> Result<&str> {
    ensure!(
        (1..=128).contains(&tag.len())
            && tag != "."
            && tag != ".."
            && tag
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.')),
        "invalid provider resource tag"
    );
    Ok(tag)
}

fn usd(value: f64) -> Result<String> {
    ensure!(value.is_finite() && value > 0.0, "USD cap must be positive");
    let scaled = (value * 1_000_000.0).round();
    ensure!(
        (1.0..=9_999_999_999.0).contains(&scaled),
        "USD cap out of range"
    );
    let micro = scaled as u64;
    Ok(format!("{}.{:06}", micro / 1_000_000, micro % 1_000_000))
}

fn credential(h: &Harness, p: &Provider) -> Result<String> {
    let name = &p.api_key_env;
    ensure!(
        name.starts_with("BAKU_")
            && name.ends_with("_API_KEY")
            && (14..=96).contains(&name.len())
            && name
                .bytes()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_'),
        "invalid api_key_env name"
    );
    let value = match h.cfg.home.extra_env.get(name) {
        Some(value) => value.clone(),
        None => {
            std::env::var(name).with_context(|| format!("missing environment variable {name}"))?
        }
    };
    ensure!(
        (1..=4096).contains(&value.len()) && value.bytes().all(|b| b.is_ascii_graphic()),
        "invalid credential in {name}"
    );
    Ok(value)
}

fn graphql(h: &Harness, p: &Provider, query: &str) -> Result<Value> {
    let key = credential(h, p)?;
    let agent = ureq::Agent::config_builder()
        .https_only(true)
        .max_redirects(0)
        .timeout_global(Some(Duration::from_secs(12)))
        .build()
        .new_agent();
    let response = agent
        .post("https://api.runpod.io/graphql")
        .header("authorization", &format!("Bearer {key}"))
        .header("content-type", "application/json")
        .header("accept", "application/json")
        .send_json(json!({"query": query}))
        .map_err(|_| anyhow::anyhow!("RunPod GraphQL request failed"))?;
    let bytes = response
        .into_body()
        .into_with_config()
        .limit(MAX_OUTPUT)
        .read_to_vec()
        .map_err(|_| anyhow::anyhow!("could not read RunPod GraphQL response"))?;
    let value: Value = serde_json::from_slice(&bytes).context("invalid RunPod GraphQL response")?;
    ensure!(
        !graphql_has_errors(&value),
        "RunPod GraphQL returned errors"
    );
    Ok(value)
}

fn graphql_has_errors(value: &Value) -> bool {
    value
        .get("errors")
        .is_some_and(|e| !e.is_null() && !e.as_array().is_some_and(Vec::is_empty))
}

fn runpod_terminate_confirmed(value: &Value) -> bool {
    if graphql_has_errors(value) {
        return false;
    }
    // RunPod's GraphQL `podTerminate` mutation returns `{"data":{"podTerminate":null}}`
    // on success (HTTP 200, no `errors`).
    value
        .get("data")
        .and_then(Value::as_object)
        .and_then(|data| data.get("podTerminate"))
        .is_some_and(|v| v.as_bool() != Some(false))
}

fn should_defer_first_delete(
    deletes_completed: usize,
    siblings_staging: bool,
    p2p_bytes_observed: u64,
    verified_frames: u32,
    total_frames: u32,
) -> bool {
    deletes_completed == 0
        && siblings_staging
        && p2p_bytes_observed == 0
        && verified_frames.saturating_mul(2) < total_frames
}

fn parse_pods(value: &Value) -> Result<Vec<Pod>> {
    let rows = match value {
        Value::Array(rows) => rows,
        Value::Object(_) => value
            .pointer("/pods")
            .or_else(|| value.pointer("/data/myself/pods"))
            .or_else(|| value.pointer("/instances"))
            .or_else(|| value.pointer("/data"))
            .and_then(Value::as_array)
            .context("list output is missing a pods array")?,
        _ => anyhow::bail!("list output must be JSON"),
    };
    ensure!(rows.len() <= 1024, "too many provider pods");
    let mut pods = Vec::new();
    let mut seen = BTreeSet::new();
    for row in rows {
        let (id, name) = match row {
            Value::String(id) => (id.clone(), String::new()),
            Value::Object(_) => {
                let id = row
                    .get("id")
                    .or_else(|| row.get("pod_id"))
                    .or_else(|| row.get("podId"))
                    .and_then(Value::as_str)
                    .context("pod object is missing id")?
                    .to_owned();
                let name = row
                    .get("name")
                    .or_else(|| row.get("tag"))
                    .or_else(|| row.get("label"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                (id, name)
            }
            _ => anyhow::bail!("invalid pod entry"),
        };
        validate_id(&id)?;
        ensure!(seen.insert(id.clone()), "duplicate provider pod ID");
        pods.push(Pod { id, name });
    }
    pods.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(pods)
}

fn template_parts(template: &str, id: Option<&str>, tag: Option<&str>) -> Result<Vec<String>> {
    let mut tokens = template.split_whitespace();
    let program = tokens.next().context("empty command template")?;
    ensure!(
        !program.contains('{') && !program.contains('}'),
        "program cannot contain placeholders"
    );
    let mut parts = vec![program.to_owned()];
    for token in tokens {
        let mut value = String::new();
        let mut rest = token;
        while let Some(start) = rest.find('{') {
            value.push_str(&rest[..start]);
            let after = &rest[start + 1..];
            let end = after
                .find('}')
                .context("unterminated template placeholder")?;
            let name = &after[..end];
            let replacement = match name {
                "id" => validate_id(id.context("template requires {id}")?)?,
                "tag" => validate_tag(tag.context("template requires {tag}")?)?,
                _ => anyhow::bail!("unknown template placeholder"),
            };
            value.push_str(replacement);
            rest = &after[end + 1..];
        }
        ensure!(!rest.contains('}'), "stray template placeholder");
        value.push_str(rest);
        parts.push(value);
    }
    Ok(parts)
}

fn run_bounded(mut cmd: Command, timeout: Duration) -> Result<std::process::Output> {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn().context("starting provider command")?;
    let stdout = child.stdout.take().context("missing child stdout")?;
    let stderr = child.stderr.take().context("missing child stderr")?;
    let out_thread = thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stdout.take(MAX_OUTPUT + 1).read_to_end(&mut buf);
        buf
    });
    let err_thread = thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stderr.take(MAX_OUTPUT + 1).read_to_end(&mut buf);
        buf
    });
    let started = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait().context("waiting for provider command")? {
            break status;
        }
        if started.elapsed() > timeout {
            let _ = child.kill();
            let _ = child.wait();
            anyhow::bail!("provider command timed out");
        }
        thread::sleep(Duration::from_millis(25));
    };
    let stdout = out_thread
        .join()
        .map_err(|_| anyhow::anyhow!("stdout reader panicked"))?;
    let stderr = err_thread
        .join()
        .map_err(|_| anyhow::anyhow!("stderr reader panicked"))?;
    Ok(std::process::Output {
        status,
        stdout,
        stderr,
    })
}

fn template_command(template: &str, id: Option<&str>, tag: Option<&str>) -> Result<Vec<u8>> {
    let parts = template_parts(template, id, tag)?;
    let mut cmd = Command::new(&parts[0]);
    cmd.args(&parts[1..]);
    let out = run_bounded(cmd, Duration::from_secs(20))?;
    ensure!(out.status.success(), "provider template command failed");
    ensure!(
        out.stdout.len() as u64 <= MAX_OUTPUT,
        "provider template output too large"
    );
    Ok(out.stdout)
}

fn live_pods(h: &Harness, p: &Provider) -> Result<Vec<Pod>> {
    match p.builtin.as_str() {
        "runpod" => {
            let value = graphql(h, p, "query { myself { pods { id name desiredStatus } } }")?;
            let rows = value
                .pointer("/data/myself/pods")
                .and_then(Value::as_array)
                .context("RunPod GraphQL response is missing pods")?;
            ensure!(rows.len() <= 1024, "too many provider pods");
            let mut pods = Vec::new();
            let mut seen = BTreeSet::new();
            for row in rows {
                let id = row
                    .get("id")
                    .and_then(Value::as_str)
                    .context("RunPod pod is missing id")?
                    .to_owned();
                validate_id(&id)?;
                let name = row
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                ensure!(seen.insert(id.clone()), "duplicate provider pod ID");
                pods.push(Pod { id, name });
            }
            pods.sort_by(|a, b| a.id.cmp(&b.id));
            Ok(pods)
        }
        "custom" => {
            let template = p
                .list_cmd
                .as_deref()
                .context("custom provider requires list_cmd JSON template")?;
            ensure!(
                !template.contains('{'),
                "list_cmd cannot take resource placeholders"
            );
            let stdout = template_command(template, None, None)?;
            let value: Value =
                serde_json::from_slice(&stdout).context("list_cmd did not print valid JSON")?;
            parse_pods(&value)
        }
        other => anyhow::bail!("unsupported provider builtin {other}"),
    }
}

fn terminate_pod(h: &Harness, p: &Provider, id: &str, tag: &str) -> Result<Value> {
    let id = validate_id(id)?;
    let tag = validate_tag(tag)?;
    match p.builtin.as_str() {
        "runpod" => {
            let mutation = format!("mutation {{ podTerminate(input: {{ podId: \"{id}\" }}) }}");
            let value = graphql(h, p, &mutation)?;
            ensure!(
                runpod_terminate_confirmed(&value),
                "provider did not confirm targeted delete"
            );
            Ok(json!({"pod_id": id, "tag": tag, "method": "graphql"}))
        }
        "custom" => {
            let template = p
                .delete_cmd
                .as_deref()
                .or(p.delete_hook.as_deref())
                .context("custom provider requires delete_cmd or delete_hook template")?;
            ensure!(
                template.contains("{id}") || template.contains("{tag}"),
                "delete template must include {id} or {tag}"
            );
            template_command(template, Some(id), Some(tag))?;
            Ok(json!({"pod_id": id, "tag": tag, "method": "template"}))
        }
        other => anyhow::bail!("unsupported provider builtin {other}"),
    }
}

fn cli_text(h: &Harness, args: &[&str]) -> Result<String> {
    match h.ba(args) {
        Ok(text) => Ok(text),
        Err(error) => {
            if h.check().is_err() {
                let mut cmd = h.command();
                cmd.args(args);
                let out = run_bounded(cmd, Duration::from_secs(45))?;
                ensure!(out.status.success(), "cleanup command failed");
                String::from_utf8(out.stdout).context("cleanup command printed invalid UTF-8")
            } else {
                Err(error)
            }
        }
    }
}

fn current_cloud_nodes(h: &Harness, provider: &str) -> Result<Vec<String>> {
    let mut stream = watch::subscribe(h)?;
    let snapshot = stream.next().context("missing initial farm snapshot")??;
    let mut ids = BTreeSet::new();
    for node in &snapshot.nodes {
        if node.role == "cloud" && node.provider == provider {
            ids.insert(node.id.clone());
        }
    }
    Ok(ids.into_iter().collect())
}

fn receipt_u64(receipt: &Value, key: &str) -> Option<u64> {
    receipt.get(key).and_then(Value::as_u64).or_else(|| {
        receipt
            .pointer(&format!("/detail/{key}"))
            .and_then(Value::as_u64)
    })
}

fn receipt_summary(receipt: &Value) -> Value {
    json!({
        "frames_rendered": receipt_u64(receipt, "frames_rendered"),
        "cache_hit_bytes": receipt_u64(receipt, "cache_hit_bytes"),
        "peer_bytes_transferred": receipt_u64(receipt, "peer_bytes_transferred"),
        "p2p_saved_bytes": receipt_u64(receipt, "p2p_saved_bytes"),
        "home_bytes_sent": receipt_u64(receipt, "home_bytes_sent"),
        "output_bytes": receipt_u64(receipt, "output_bytes"),
        "elapsed_ms": receipt_u64(receipt, "elapsed_ms"),
        "cycles": receipt.get("cycles"),
        "device": receipt.get("device"),
        "out_dir": receipt.get("out_dir"),
    })
}

#[derive(Default)]
struct Observed {
    snapshots: u64,
    max_active_pods: u32,
    last_active_pods: u32,
    max_hourly_micro: u64,
    last_hourly_micro: u64,
    max_job_cache_hit_bytes: u64,
    max_job_peer_bytes: u64,
    max_job_p2p_saved_bytes: u64,
    max_link_p2p_bytes: u64,
    max_job_output_bytes: u64,
    max_job_verified: u32,
    max_job_total: u32,
    max_job_retries: u32,
    max_active_cloud: usize,
}

impl Observed {
    fn update(&mut self, snapshot: &Snapshot, w: &Workload, provider: &str) {
        self.snapshots += 1;
        self.last_active_pods = snapshot.active_pods;
        self.max_active_pods = self.max_active_pods.max(snapshot.active_pods);
        self.last_hourly_micro = snapshot.hourly_micro;
        self.max_hourly_micro = self.max_hourly_micro.max(snapshot.hourly_micro);
        let active_cloud = snapshot
            .nodes
            .iter()
            .filter(|n| {
                n.role == "cloud"
                    && n.provider == provider
                    && n.state == "rendering"
                    && !n.leased_frames.is_empty()
            })
            .count();
        self.max_active_cloud = self.max_active_cloud.max(active_cloud);
        for job in &snapshot.jobs {
            if job.session != "chaos"
                || job.total != w.frames
                || !matches!(job.stage.as_str(), "render" | "publishing")
            {
                continue;
            }
            self.max_job_cache_hit_bytes = self.max_job_cache_hit_bytes.max(job.cache_hit_bytes);
            self.max_job_peer_bytes = self.max_job_peer_bytes.max(job.peer_bytes_transferred);
            self.max_job_p2p_saved_bytes = self.max_job_p2p_saved_bytes.max(job.p2p_saved_bytes);
            self.max_job_output_bytes = self.max_job_output_bytes.max(job.output_bytes);
            self.max_job_verified = self.max_job_verified.max(job.verified);
            self.max_job_total = self.max_job_total.max(job.total);
            self.max_job_retries = self.max_job_retries.max(job.retries);
        }
        for link in &snapshot.links {
            let kind = link.kind.to_ascii_lowercase();
            if kind.contains("p2p") || kind.contains("peer") {
                self.max_link_p2p_bytes = self.max_link_p2p_bytes.max(link.bytes_transferred);
            }
        }
    }

    fn json(&self) -> Value {
        json!({
            "snapshots": self.snapshots,
            "last_active_pods": self.last_active_pods,
            "max_active_pods": self.max_active_pods,
            "last_hourly_micro": self.last_hourly_micro,
            "max_hourly_micro": self.max_hourly_micro,
            "max_active_cloud": self.max_active_cloud,
            "max_job_cache_hit_bytes": self.max_job_cache_hit_bytes,
            "max_job_peer_bytes": self.max_job_peer_bytes,
            "max_job_p2p_saved_bytes": self.max_job_p2p_saved_bytes,
            "max_link_p2p_bytes": self.max_link_p2p_bytes,
            "max_job_output_bytes": self.max_job_output_bytes,
            "max_job_verified": self.max_job_verified,
            "max_job_total": self.max_job_total,
            "max_job_retries": self.max_job_retries,
        })
    }
}

/// End-to-end SLA for a cloud orchestrator (e.g. RunPod `podTerminate`) to
/// actually stop a terminated pod and for the broker to observe the drop.
const CLOUD_TERMINATE_DROP_SLA_S: f64 = 90.0;
/// Maximum broker reaction latency to drop `active_pods` and `hourly_micro`
/// once the terminated node is observed disconnected/expired/dead in a
/// `FarmWatch` snapshot.
const BROKER_DROP_REACTION_SLA_S: f64 = 2.0;

fn node_is_gone_or_dead(state: &str, health_status: &str) -> bool {
    matches!(
        state,
        "offline" | "disconnected" | "terminated" | "dead" | "expired"
    ) || matches!(health_status, "terminated" | "unhealthy" | "dead")
}

fn evaluate_drop_latency(
    delete_num: usize,
    drop_s: f64,
    broker_reaction_s: f64,
    p2p_bytes: u64,
) -> Option<String> {
    if drop_s >= CLOUD_TERMINATE_DROP_SLA_S {
        return Some(format!(
            "targeted delete {delete_num} took {drop_s:.3}s after terminate confirmation to drop pod and rate (SLA < {CLOUD_TERMINATE_DROP_SLA_S:.1}s, broker_reaction_s={broker_reaction_s:.3}s, p2p_bytes={p2p_bytes})"
        ));
    }
    if broker_reaction_s >= BROKER_DROP_REACTION_SLA_S {
        return Some(format!(
            "targeted delete {delete_num} broker took {broker_reaction_s:.3}s after node disconnect/expiry to drop pod and rate (SLA < {BROKER_DROP_REACTION_SLA_S:.1}s, drop_s={drop_s:.3}s, p2p_bytes={p2p_bytes})"
        ));
    }
    None
}

struct PendingDrop {
    node_id: String,
    active_pods_before: u32,
    hourly_micro_before: u64,
    started: Instant,
    confirmed_at: Instant,
    disconnected_at: Option<Instant>,
    delete_index: usize,
}

struct Target {
    node_id: String,
    frame: i32,
    job_total: u32,
    job_verified: u32,
}

pub struct Cloud<'a> {
    h: &'a Harness,
    provider: Provider,
    keep_warm_s: u64,
    max_usd: String,
    known_rows: BTreeMap<String, OwnedRow>,
    known_id_tags: BTreeMap<String, String>,
    node_map: BTreeMap<String, MappedPod>,
    baseline: BTreeSet<String>,
    cleaned: bool,
    last_report: Option<Value>,
}

impl<'a> Cloud<'a> {
    pub fn setup(h: &'a Harness, p: &Provider) -> Result<Self> {
        ensure!(valid_name(&p.name), "invalid provider name");
        ensure!(
            matches!(p.builtin.as_str(), "runpod" | "custom"),
            "unsupported provider builtin"
        );
        ensure!((1..=32).contains(&p.count), "provider count must be 1..=32");
        let max_usd = usd(p.max_usd)?;
        let max_hourly = usd(p.max_usd_per_hour)?;
        let _ = credential(h, p)?;
        let baseline = live_pods(h, p)?
            .into_iter()
            .map(|pod| pod.id)
            .collect::<BTreeSet<_>>();
        let lifetime = h.cfg.run.timeout_s.clamp(120, 1800);
        let idle = lifetime.min(600);
        let keep_warm_s = idle.clamp(1, 480);
        let mut args = vec![
            "farm".to_owned(),
            "provider".to_owned(),
            "add".to_owned(),
            p.name.clone(),
            "--builtin".to_owned(),
            "runpod".to_owned(),
            "--api-key-env".to_owned(),
            p.api_key_env.clone(),
            "--image".to_owned(),
            p.image.clone(),
            "--funding-project".to_owned(),
            p.funding_project.clone(),
            "--funding-cap-usd".to_owned(),
            max_usd.clone(),
            "--sandbox-ready".to_owned(),
            "--max-instances".to_owned(),
            p.count.to_string(),
            "--max-usd-per-hour".to_owned(),
            max_hourly,
            "--max-total-usd".to_owned(),
            max_usd.clone(),
            "--idle-shutdown-s".to_owned(),
            idle.to_string(),
            "--max-lifetime-s".to_owned(),
            lifetime.to_string(),
        ];
        if let Some(region) = &p.cloud_region {
            args.extend(["--cloud-region".to_owned(), region.clone()]);
        }
        if let Some(volume) = &p.cloud_volume {
            args.extend(["--cloud-volume".to_owned(), volume.clone()]);
        }
        if p.builtin == "custom" {
            args.splice(
                4..6,
                [
                    "--file".into(),
                    p.provider_file.clone().context("missing provider_file")?,
                    "--origin".into(),
                    p.origin.clone().context("missing origin")?,
                ],
            );
        }
        let refs: Vec<&str> = args.iter().map(String::as_str).collect();
        h.ba(&refs)
            .context("installing private capped cloud provider")?;
        h.cloud_pending.set(true);
        let cloud = Self {
            h,
            provider: p.clone(),
            keep_warm_s,
            max_usd,
            known_rows: BTreeMap::new(),
            known_id_tags: BTreeMap::new(),
            node_map: BTreeMap::new(),
            baseline,
            cleaned: false,
            last_report: None,
        };
        let dry = cloud.dry_run(h, p.count)?;
        let new = dry
            .get("new")
            .and_then(Value::as_u64)
            .context("dry-run missing new")?;
        let reusable = dry
            .get("reusable_if_ready")
            .and_then(Value::as_u64)
            .context("dry-run missing reusable_if_ready")?;
        ensure!(
            new + reusable == u64::from(p.count),
            "dry-run did not account for every requested machine"
        );
        ensure!(
            dry.get("reservation").is_some_and(Value::is_object),
            "missing dry-run reservation"
        );
        Ok(cloud)
    }

    fn dry_run(&self, h: &Harness, count: u32) -> Result<Value> {
        let count_s = count.to_string();
        let keep_s = format!("{}s", self.keep_warm_s);
        let mut args = vec![
            "farm",
            "up",
            "--provider",
            self.provider.name.as_str(),
            "--preset",
            self.provider.preset.as_str(),
            "--count",
            count_s.as_str(),
            "--keep-warm",
            keep_s.as_str(),
            "--max-usd",
            self.max_usd.as_str(),
            "--dry-run",
        ];
        if let Some(region) = &self.provider.cloud_region {
            args.extend(["--cloud-region", region.as_str()]);
        }
        if let Some(volume) = &self.provider.cloud_volume {
            args.extend(["--cloud-volume", volume.as_str()]);
        }
        let text = h.ba(&args)?;
        let value: Value = serde_json::from_str(&text).context("invalid farm dry-run JSON")?;
        ensure!(
            value.get("dry_run") == Some(&Value::Bool(true)),
            "expected dry-run receipt"
        );
        Ok(value)
    }

    pub(crate) fn render_flags(&self) -> Vec<String> {
        let mut flags = vec![
            "--provider".into(),
            self.provider.name.clone(),
            "--preset".into(),
            self.provider.preset.clone(),
            "--count".into(),
            self.provider.count.to_string(),
            "--keep-warm".into(),
            format!("{}s", self.keep_warm_s),
            "--max-usd".into(),
            self.max_usd.clone(),
        ];
        if self.provider.cloud_only {
            flags.push("--cloud-only".into());
        }
        if let Some(region) = &self.provider.cloud_region {
            flags.extend(["--cloud-region".into(), region.clone()]);
        }
        if let Some(volume) = &self.provider.cloud_volume {
            flags.extend(["--cloud-volume".into(), volume.clone()]);
        }
        flags
    }

    fn status_rows(&mut self, h: &Harness) -> Result<Vec<OwnedRow>> {
        let text = cli_text(h, &["farm", "status", "--provider", &self.provider.name])?;
        let value: Value = serde_json::from_str(&text).context("invalid farm status JSON")?;
        let instances = value
            .get("instances")
            .and_then(Value::as_array)
            .context("farm status is missing instances")?;
        let mut rows = Vec::new();
        for row in instances {
            let tag = row
                .get("tag")
                .and_then(Value::as_str)
                .context("ledger row is missing tag")?
                .to_owned();
            validate_tag(&tag)?;
            let invite = row
                .get("invite")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let id = match row.get("id") {
                Some(Value::String(id)) => {
                    validate_id(id)?;
                    Some(id.clone())
                }
                Some(Value::Null) | None => None,
                _ => anyhow::bail!("invalid ledger id"),
            };
            let entry = OwnedRow {
                invite,
                id: id.clone(),
                tag: tag.clone(),
            };
            if let Some(id) = id {
                self.known_id_tags.insert(id, tag);
            }
            self.known_rows.insert(entry.tag.clone(), entry.clone());
            rows.push(entry);
        }
        Ok(rows)
    }

    fn refresh_owned(&mut self, h: &Harness) -> Result<()> {
        self.status_rows(h)?;
        Ok(())
    }

    fn is_owned(&self, pod: &Pod) -> bool {
        // Never act on pre-run resources. A provider may have accepted a
        // tagged create before its id made it back into the local ledger.
        if self.baseline.contains(&pod.id) {
            return false;
        }
        match self.known_id_tags.get(&pod.id) {
            Some(tag) => pod.name.is_empty() || *tag == pod.name,
            None => {
                !pod.name.is_empty()
                    && self
                        .known_rows
                        .get(&pod.name)
                        .is_some_and(|r| r.id.is_none())
            }
        }
    }

    fn owned_live_from(&self, live: &[Pod]) -> Result<Vec<Pod>> {
        let mut owned = Vec::new();
        let mut seen = BTreeSet::new();
        for pod in live {
            if !self.is_owned(pod) || !seen.insert(pod.id.clone()) {
                continue;
            }
            let tag = match self.known_id_tags.get(&pod.id) {
                Some(expected) => {
                    if !pod.name.is_empty() {
                        ensure!(pod.name == *expected, "owned pod tag mismatch");
                    }
                    expected.clone()
                }
                None => pod.name.clone(),
            };
            validate_id(&pod.id)?;
            validate_tag(&tag)?;
            owned.push(Pod {
                id: pod.id.clone(),
                name: tag,
            });
        }
        owned.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(owned)
    }

    fn owned_live(&self, h: &Harness) -> Result<Vec<Pod>> {
        let live = live_pods(h, &self.provider)?;
        self.owned_live_from(&live)
    }

    fn prewarm_mapped(&mut self, h: &Harness) -> Result<Value> {
        let mut steps = Vec::new();
        for count in 1..=self.provider.count {
            let before_tags: BTreeSet<String> =
                self.known_rows.values().map(|r| r.tag.clone()).collect();
            let count_s = count.to_string();
            let keep_s = format!("{}s", self.keep_warm_s);
            let mut args = vec![
                "farm",
                "up",
                "--provider",
                self.provider.name.as_str(),
                "--preset",
                self.provider.preset.as_str(),
                "--count",
                count_s.as_str(),
                "--keep-warm",
                keep_s.as_str(),
                "--max-usd",
                self.max_usd.as_str(),
            ];
            if let Some(region) = &self.provider.cloud_region {
                args.extend(["--cloud-region", region.as_str()]);
            }
            if let Some(volume) = &self.provider.cloud_volume {
                args.extend(["--cloud-volume", volume.as_str()]);
            }
            let text = h.ba(&args)?;
            let summary: Value = serde_json::from_str(&text).context("invalid farm up JSON")?;
            ensure!(
                summary.get("created").and_then(Value::as_u64) == Some(1),
                "incremental farm up did not create exactly one pod"
            );
            let rows = self.status_rows(h)?;
            let new_rows: Vec<&OwnedRow> = rows
                .iter()
                .filter(|r| !before_tags.contains(&r.tag))
                .collect();
            ensure!(
                new_rows.len() == 1,
                "could not uniquely identify the newly provisioned pod"
            );
            let row = new_rows[0].clone();
            let pod_id = row.id.clone().context("new provider pod has no ID")?;
            validate_id(&pod_id)?;
            ensure!(!row.invite.is_empty(), "new provider pod has no invite");
            let invites = summary
                .get("invites")
                .and_then(Value::as_array)
                .context("farm up receipt is missing invites")?;
            ensure!(
                invites
                    .iter()
                    .any(|v| v.as_str() == Some(row.invite.as_str())),
                "new pod invite missing from farm up receipt"
            );
            let deadline = Instant::now() + Duration::from_secs(5);
            let node_id = loop {
                let nodes = current_cloud_nodes(h, &self.provider.name)?;
                let new_nodes: Vec<String> = nodes
                    .into_iter()
                    .filter(|id| !self.node_map.contains_key(id))
                    .collect();
                if new_nodes.len() == 1 {
                    break new_nodes[0].clone();
                }
                ensure!(new_nodes.len() <= 1, "ambiguous new cloud node mapping");
                ensure!(
                    Instant::now() < deadline,
                    "new cloud node did not appear in BKU1 snapshot"
                );
                h.pause(Duration::from_millis(200))?;
            };
            ensure!(
                node_id.len() == 64
                    && node_id
                        .bytes()
                        .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
                "invalid cloud node id"
            );
            self.node_map.insert(
                node_id.clone(),
                MappedPod {
                    id: pod_id.clone(),
                    tag: row.tag.clone(),
                    invite: row.invite.clone(),
                },
            );
            steps.push(json!({
                "node_id": node_id,
                "pod_id": pod_id,
                "tag": row.tag,
                    "created": summary.get("created"),
                "reused": summary.get("reused"),
            }));
        }
        ensure!(
            self.node_map.len() == self.provider.count as usize,
            "incomplete node-to-pod mapping"
        );
        let live = live_pods(h, &self.provider)?;
        for mapped in self.node_map.values() {
            ensure!(
                live.iter().any(|pod| {
                    pod.id == mapped.id && (pod.name.is_empty() || pod.name == mapped.tag)
                }),
                "mapped pod is not live"
            );
        }
        Ok(json!(steps))
    }

    pub fn cleanup(&mut self, h: &Harness) -> Result<Value> {
        if self.cleaned {
            return Ok(self
                .last_report
                .clone()
                .unwrap_or_else(|| json!({"provider": self.provider.name, "clean": true})));
        }
        let mut warnings = Vec::new();
        let mut errors = Vec::new();
        let mut down_runs = 0u32;
        let mut reconcile_runs = 0u32;
        let mut direct_deletes = Vec::new();
        if let Err(error) = self.refresh_owned(h) {
            warnings.push(format!("status before cleanup: {error}"));
        }
        let mut clean = false;
        let mut final_live = Vec::new();
        let mut final_owned = Vec::new();
        for round in 0..3 {
            let down_args = ["farm", "down", "--provider", self.provider.name.as_str()];
            match cli_text(h, &down_args) {
                Ok(_) => down_runs += 1,
                Err(error) => errors.push(format!("down: {error}")),
            }
            let reconcile_args = [
                "farm",
                "reconcile",
                "--provider",
                self.provider.name.as_str(),
            ];
            match cli_text(h, &reconcile_args) {
                Ok(_) => reconcile_runs += 1,
                Err(error) => errors.push(format!("reconcile: {error}")),
            }
            let _ = self.refresh_owned(h);
            let live = match live_pods(h, &self.provider) {
                Ok(live) => live,
                Err(error) => {
                    errors.push(format!("pod audit: {error}"));
                    break;
                }
            };
            let owned = match self.owned_live_from(&live) {
                Ok(owned) => owned,
                Err(error) => {
                    errors.push(format!("ownership audit: {error}"));
                    break;
                }
            };
            if !owned.is_empty() {
                for pod in &owned {
                    match terminate_pod(h, &self.provider, &pod.id, &pod.name) {
                        Ok(value) => direct_deletes.push(value),
                        Err(error) => errors.push(format!("direct delete: {error}")),
                    }
                }
                let until = Instant::now() + Duration::from_secs(8);
                loop {
                    let live = match live_pods(h, &self.provider) {
                        Ok(live) => live,
                        Err(error) => {
                            errors.push(format!("pod audit: {error}"));
                            break;
                        }
                    };
                    let remaining = self.owned_live_from(&live)?;
                    if remaining.is_empty() || Instant::now() >= until {
                        break;
                    }
                    thread::sleep(Duration::from_millis(250));
                }
            }
            let live = match live_pods(h, &self.provider) {
                Ok(live) => live,
                Err(error) => {
                    errors.push(format!("pod audit: {error}"));
                    break;
                }
            };
            let owned = match self.owned_live_from(&live) {
                Ok(owned) => owned,
                Err(error) => {
                    errors.push(format!("ownership audit: {error}"));
                    break;
                }
            };
            let ledger_remaining = match self.status_rows(h) {
                Ok(rows) => rows.len(),
                Err(error) => {
                    errors.push(format!("ledger audit: {error}"));
                    usize::MAX
                }
            };
            final_live = live;
            final_owned = owned;
            if cleanup_is_clean(final_owned.len(), ledger_remaining) {
                clean = true;
                break;
            }
            if round == 2 {
                errors.push(format!(
                    "owned pods or ledger liability remained: pods={}, ledger={}",
                    final_owned.len(),
                    ledger_remaining
                ));
            }
        }
        if !clean || down_runs == 0 || reconcile_runs == 0 {
            if down_runs == 0 || reconcile_runs == 0 {
                errors.push("down or reconcile did not complete".to_owned());
            }
            anyhow::bail!(
                "cloud cleanup failed for {}: {}",
                self.provider.name,
                errors.join("; ")
            );
        }
        let mut removed = false;
        match cli_text(h, &["farm", "provider", "rm", &self.provider.name]) {
            Ok(_) => removed = true,
            Err(error) => warnings.push(format!("provider rm: {error}")),
        }
        let unrelated = unrelated_live_ids(&final_live, &self.baseline, |pod| self.is_owned(pod));
        let report = json!({
            "provider": self.provider.name,
            "clean": true,
            "success": true,
            "down_runs": down_runs,
            "reconcile_runs": reconcile_runs,
            "direct_deletes": direct_deletes,
            "owned_live_after": final_owned.iter().map(|p| json!({"id": p.id, "tag": p.name})).collect::<Vec<_>>(),
            "unrelated_live": unrelated,
            "ledger_remaining": 0,
            "provider_removed": removed,
            "warnings": warnings,
        });
        self.h.cloud_pending.set(false);
        self.cleaned = true;
        self.last_report = Some(report.clone());
        Ok(report)
    }
}

impl Drop for Cloud<'_> {
    fn drop(&mut self) {
        if !self.cleaned
            && let Err(error) = self.cleanup(self.h)
        {
            eprintln!("cloud cleanup failed: {error}");
        }
    }
}

fn run_watched(
    h: &Harness,
    w: &Workload,
    out: &Path,
    extra: &[&str],
    provider: &str,
) -> Result<(Value, Observed, Vec<String>)> {
    let mut stream = watch::subscribe_poll(h)?;
    let initial = watch::initial_snapshot(&mut stream)?;
    let mut obs = Observed::default();
    obs.update(&initial, w, provider);
    let mut render = h.render(w, out, extra)?;
    loop {
        h.check()?;
        let item = match stream.next() {
            Some(item) => item,
            None => break,
        };
        if let Some(snapshot) = item? {
            obs.update(&snapshot, w, provider);
        }
        if render.finished()? {
            break;
        }
    }
    let receipt = render.wait()?;
    let hashes = h.audit(w, out)?;
    Ok((receipt, obs, hashes))
}

fn check_receipt(receipt: &Value, w: &Workload, failures: &mut Vec<String>) {
    if receipt_u64(receipt, "frames_rendered") != Some(u64::from(w.frames)) {
        failures.push(format!("render receipt frames_rendered != {}", w.frames));
    }
    if receipt.get("ok").and_then(Value::as_bool) == Some(false) {
        failures.push("render reported ok=false".to_owned());
    }
}

fn check_hashes(hashes: &[String], w: &Workload, failures: &mut Vec<String>) {
    if hashes.len() != w.frames as usize {
        failures.push(format!(
            "audit produced {} hashes for {} frames",
            hashes.len(),
            w.frames
        ));
    }
    if hashes
        .iter()
        .any(|h| h.len() != 64 || !h.bytes().all(|b| b.is_ascii_hexdigit()))
    {
        failures.push("audit produced invalid SHA256 hex".to_owned());
    }
}

pub fn reuse(h: &Harness, w: &Workload, p: &Provider, cloud: &mut Cloud<'_>) -> Result<Value> {
    ensure!(
        p.cloud_only || w.calibration != "off",
        "cloud render requires farm calibration unless cloud_only is enabled"
    );
    ensure!(p.count >= 1, "reuse requires at least one cloud worker");
    let out1 = h.root.join(format!("f6-reuse-1-{}", p.name));
    let out2 = h.root.join(format!("f6-reuse-2-{}", p.name));
    for dir in [&out1, &out2] {
        ensure!(
            !dir.exists(),
            "output directory must be fresh: {}",
            dir.display()
        );
        fs::create_dir_all(dir)?;
    }
    let mut failures = Vec::new();
    let extra = cloud.render_flags();
    let refs: Vec<&str> = extra.iter().map(String::as_str).collect();

    let (r1, o1, h1) = run_watched(h, w, &out1, &refs, &p.name)?;
    check_receipt(&r1, w, &mut failures);
    check_hashes(&h1, w, &mut failures);
    cloud.status_rows(h)?;
    let live1 = cloud.owned_live(h)?;
    if live1.len() != p.count as usize {
        failures.push(format!(
            "first run left {} live owned pods, expected {}",
            live1.len(),
            p.count
        ));
    }
    let ids1: Vec<String> = live1.iter().map(|pod| pod.id.clone()).collect();
    let tags1: Vec<String> = live1.iter().map(|pod| pod.name.clone()).collect();

    let dry2 = cloud.dry_run(h, p.count)?;
    let new2 = dry2.get("new").and_then(Value::as_u64).unwrap_or(u64::MAX);
    let reusable2 = dry2
        .get("reusable_if_ready")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let can_reuse = new2 == 0 && reusable2 >= u64::from(p.count);
    if !can_reuse {
        failures.push(format!(
            "warm reuse dry-run requested new={new2} reusable={reusable2}"
        ));
    }

    let mut run2 = None;
    let mut identical_live_ids = false;
    if can_reuse {
        let (r2, o2, h2) = run_watched(h, w, &out2, &refs, &p.name)?;
        check_receipt(&r2, w, &mut failures);
        check_hashes(&h2, w, &mut failures);
        cloud.status_rows(h)?;
        let live2 = cloud.owned_live(h)?;
        if live2.len() != p.count as usize {
            failures.push(format!(
                "second run left {} live owned pods, expected {}",
                live2.len(),
                p.count
            ));
        }
        let ids2: Vec<String> = live2.iter().map(|pod| pod.id.clone()).collect();
        let tags2: Vec<String> = live2.iter().map(|pod| pod.name.clone()).collect();
        identical_live_ids = !ids1.is_empty() && ids1 == ids2 && tags1 == tags2;
        if !identical_live_ids {
            failures.push("live pod identities changed across warm reuse".to_owned());
        }
        let receipt_hits = receipt_u64(&r2, "cache_hit_bytes").unwrap_or(0);
        let watch_hits = o2.max_job_cache_hit_bytes;
        let hits = receipt_hits.max(watch_hits);
        if o2.max_active_cloud == 0 {
            failures.push("warm cloud worker never received a lease".into());
        }
        if hits == 0 {
            failures.push("warm reuse produced zero cache hits".to_owned());
        }
        run2 = Some(json!({
            "receipt": receipt_summary(&r2),
            "watch": o2.json(),
            "sha256": h2,
            "live_ids": ids2,
            "live_tags": tags2,
            "cache_hit_bytes": hits,
            "receipt_cache_hit_bytes": receipt_hits,
            "watch_cache_hit_bytes": watch_hits,
        }));
    }

    ensure!(
        failures.is_empty(),
        "F6 reuse failed: {}",
        failures.join("; ")
    );
    Ok(json!({
        "success": true,
        "provider": p.name,
        "workload": w.name,
        "dry_run_second": dry2,
        "run1": {
            "receipt": receipt_summary(&r1),
            "watch": o1.json(),
            "sha256": h1,
            "live_ids": ids1,
            "live_tags": tags1,
        },
        "run2": run2,
        "identical_live_ids": identical_live_ids,
    }))
}

fn select_active_target(
    snapshot: &Snapshot,
    w: &Workload,
    provider: &str,
    nodes: &BTreeMap<String, MappedPod>,
    tried: &BTreeSet<String>,
) -> Option<Target> {
    let job = snapshot.jobs.iter().find(|j| {
        j.session == "chaos"
            && j.stage == "render"
            && j.total == w.frames
            && j.verified < j.total
            && j.frames.iter().any(|f| f.state == 1)
    })?;
    let mut candidates = Vec::new();
    for (index, node) in snapshot.nodes.iter().enumerate() {
        if node.role != "cloud"
            || node.provider != provider
            || node.state != "rendering"
            || node.leased_frames.is_empty()
            || tried.contains(&node.id)
            || !nodes.contains_key(&node.id)
        {
            continue;
        }
        let frame = job.frames.iter().find(|f| {
            f.state == 1 && f.owner as usize == index && node.leased_frames.contains(&f.number)
        });
        if let Some(frame) = frame {
            candidates.push(Target {
                node_id: node.id.clone(),
                frame: frame.number,
                job_total: job.total,
                job_verified: job.verified,
            });
        }
    }
    candidates.sort_by(|a, b| a.node_id.cmp(&b.node_id));
    candidates.into_iter().next()
}

pub fn loss(h: &Harness, w: &Workload, p: &Provider, cloud: &mut Cloud<'_>) -> Result<Value> {
    ensure!(
        p.cloud_only || w.calibration != "off",
        "cloud render requires farm calibration unless cloud_only is enabled"
    );
    ensure!(p.count >= 2, "loss requires at least two cloud workers");
    let out = h.root.join(format!("f4-loss-{}", p.name));
    ensure!(
        !out.exists(),
        "output directory must be fresh: {}",
        out.display()
    );
    fs::create_dir_all(&out)?;
    let mut failures = Vec::new();
    let prewarm = cloud.prewarm_mapped(h)?;
    let dry = cloud.dry_run(h, p.count)?;
    let dry_new = dry.get("new").and_then(Value::as_u64).unwrap_or(u64::MAX);
    let dry_reusable = dry
        .get("reusable_if_ready")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    ensure!(
        dry_new == 0 && dry_reusable >= u64::from(p.count),
        "provisioned pool is not reusable (new={dry_new}, reusable={dry_reusable})"
    );
    let extra = cloud.render_flags();
    let refs: Vec<&str> = extra.iter().map(String::as_str).collect();

    let mut stream = watch::subscribe_poll(h)?;
    let initial = watch::initial_snapshot(&mut stream)?;
    let mut obs = Observed::default();
    obs.update(&initial, w, &p.name);
    let mut render = h.render(w, &out, &refs)?;

    let mut pending: Option<PendingDrop> = None;
    let mut deletes: Vec<Value> = Vec::new();
    let mut tried_nodes = BTreeSet::new();
    let mut deleted_pods = BTreeSet::new();
    let mut next_delete_at = Instant::now();
    let mut exited: Option<Instant> = None;
    let mut watch_open = true;
    loop {
        h.check()?;
        let item = match stream.next() {
            Some(item) => item,
            None => {
                watch_open = false;
                break;
            }
        };
        let Some(snapshot) = item? else {
            if render.finished()? {
                let start = exited.get_or_insert_with(Instant::now);
                let pending_done = pending.as_ref().is_none_or(|pd| {
                    pd.confirmed_at.elapsed().as_secs_f64() >= CLOUD_TERMINATE_DROP_SLA_S
                });
                if start.elapsed() >= Duration::from_secs(3) && pending_done {
                    break;
                }
            } else {
                exited = None;
            }
            continue;
        };
        obs.update(&snapshot, w, &p.name);
        if let Some(mut pd) = pending.take() {
            let now = Instant::now();
            let pod_drop = snapshot.active_pods < pd.active_pods_before;
            let rate_drop = snapshot.hourly_micro < pd.hourly_micro_before;
            let node = snapshot.nodes.iter().find(|n| n.id == pd.node_id);
            let node_inactive = !node.is_some_and(|n| n.state == "rendering");
            let node_gone_or_dead =
                node.is_none_or(|n| node_is_gone_or_dead(&n.state, &n.health_status));
            if node_gone_or_dead && pd.disconnected_at.is_none() {
                pd.disconnected_at = Some(now);
            }
            if pod_drop && rate_drop && node_inactive {
                let drop_s = now.duration_since(pd.confirmed_at).as_secs_f64();
                let total_drop_s = now.duration_since(pd.started).as_secs_f64();
                let broker_reaction_s = pd
                    .disconnected_at
                    .map_or(0.0, |t| now.duration_since(t).as_secs_f64());
                let observed_p2p = obs
                    .max_job_peer_bytes
                    .max(obs.max_job_p2p_saved_bytes)
                    .max(obs.max_link_p2p_bytes);
                deletes[pd.delete_index]["drop_observed"] = json!(true);
                deletes[pd.delete_index]["drop_s"] = json!(drop_s);
                deletes[pd.delete_index]["total_drop_s"] = json!(total_drop_s);
                deletes[pd.delete_index]["broker_reaction_s"] = json!(broker_reaction_s);
                deletes[pd.delete_index]["pod_drop"] = json!(pod_drop);
                deletes[pd.delete_index]["rate_drop"] = json!(rate_drop);
                deletes[pd.delete_index]["after_active_pods"] = json!(snapshot.active_pods);
                deletes[pd.delete_index]["after_hourly_micro"] = json!(snapshot.hourly_micro);
                deletes[pd.delete_index]["within_2s"] = json!(drop_s < 2.0);
                deletes[pd.delete_index]["within_sla"] =
                    json!(drop_s < CLOUD_TERMINATE_DROP_SLA_S);
                deletes[pd.delete_index]["broker_within_2s"] =
                    json!(broker_reaction_s < BROKER_DROP_REACTION_SLA_S);
                if let Some(msg) = evaluate_drop_latency(
                    pd.delete_index + 1,
                    drop_s,
                    broker_reaction_s,
                    observed_p2p,
                ) {
                    failures.push(msg);
                }
                next_delete_at = Instant::now() + Duration::from_secs(1);
            } else {
                pending = Some(pd);
            }
        }
        let finished = render.finished()?;
        if finished {
            let start = exited.get_or_insert_with(Instant::now);
            let pending_done = pending.as_ref().is_none_or(|pd| {
                pd.confirmed_at.elapsed().as_secs_f64() >= CLOUD_TERMINATE_DROP_SLA_S
            });
            if start.elapsed() >= Duration::from_secs(3) && pending_done {
                break;
            }
        } else {
            exited = None;
        }
        if pending.is_none()
            && deletes.len() < 2
            && tried_nodes.len() < 4
            && Instant::now() >= next_delete_at
        {
            let siblings_staging = snapshot
                .nodes
                .iter()
                .any(|n| n.role == "cloud" && n.provider == p.name && n.state == "staging");
            let observed_p2p = obs
                .max_job_peer_bytes
                .max(obs.max_job_p2p_saved_bytes)
                .max(obs.max_link_p2p_bytes);
            if should_defer_first_delete(
                deletes.len(),
                siblings_staging,
                observed_p2p,
                obs.max_job_verified,
                w.frames,
            ) {
                continue;
            }
            let Some(target) =
                select_active_target(&snapshot, w, &p.name, &cloud.node_map, &tried_nodes)
            else {
                continue;
            };
            let Some(mapped) = cloud.node_map.get(&target.node_id).cloned() else {
                failures.push("active cloud node has no owned pod mapping".to_owned());
                tried_nodes.insert(target.node_id);
                continue;
            };
            let rows = match cloud.status_rows(h) {
                Ok(rows) => rows,
                Err(error) => {
                    failures.push(format!("status before targeted delete: {error}"));
                    tried_nodes.insert(target.node_id);
                    continue;
                }
            };
            let owns = rows.iter().any(|row| {
                row.invite == mapped.invite
                    && row.id.as_deref() == Some(mapped.id.as_str())
                    && row.tag == mapped.tag
            });
            if !owns {
                failures.push("targeted pod is no longer in the owned ledger row".to_owned());
                tried_nodes.insert(target.node_id);
                continue;
            }
            let live = match live_pods(h, p) {
                Ok(live) => live,
                Err(error) => {
                    failures.push(format!("live audit before targeted delete: {error}"));
                    tried_nodes.insert(target.node_id);
                    continue;
                }
            };
            if !live
                .iter()
                .any(|pod| pod.id == mapped.id && (pod.name.is_empty() || pod.name == mapped.tag))
            {
                failures.push("targeted pod is missing from the live provider list".to_owned());
                tried_nodes.insert(target.node_id);
                continue;
            }
            if cloud.baseline.contains(&mapped.id) || deleted_pods.contains(&mapped.id) {
                failures.push("refusing to delete a baseline or duplicate pod".to_owned());
                tried_nodes.insert(target.node_id);
                continue;
            }
            let active_pods_before = snapshot.active_pods;
            let hourly_micro_before = snapshot.hourly_micro;
            let started = Instant::now();
            match terminate_pod(h, p, &mapped.id, &mapped.tag) {
                Ok(_) => {
                    let confirmed_at = Instant::now();
                    let response_s = confirmed_at.duration_since(started).as_secs_f64();
                    tried_nodes.insert(target.node_id.clone());
                    deleted_pods.insert(mapped.id.clone());
                    let index = deletes.len();
                    deletes.push(json!({
                        "node_id": target.node_id,
                        "pod_id": mapped.id,
                        "tag": mapped.tag,
                        "active_frame": target.frame,
                        "job_total": target.job_total,
                        "job_verified_before": target.job_verified,
                        "before_active_pods": active_pods_before,
                        "before_hourly_micro": hourly_micro_before,
                        "delete_response_s": response_s,
                        "drop_observed": false,
                        "drop_s": null,
                        "total_drop_s": null,
                        "broker_reaction_s": null,
                        "pod_drop": false,
                        "rate_drop": false,
                        "within_2s": false,
                        "within_sla": false,
                        "broker_within_2s": false,
                    }));
                    pending = Some(PendingDrop {
                        node_id: target.node_id,
                        active_pods_before,
                        hourly_micro_before,
                        started,
                        confirmed_at,
                        disconnected_at: None,
                        delete_index: index,
                    });
                }
                Err(error) => {
                    tried_nodes.insert(target.node_id);
                    failures.push(format!("targeted delete failed: {error}"));
                    next_delete_at = Instant::now() + Duration::from_secs(1);
                }
            }
        }
    }
    if !watch_open {
        failures.push("farm watch closed before render completed".to_owned());
    }
    if let Some(pd) = pending {
        failures.push(format!(
            "pod drop was not observed for targeted delete {}",
            pd.delete_index + 1
        ));
    }
    let receipt = match render.wait() {
        Ok(receipt) => Some(receipt),
        Err(error) => {
            failures.push(format!("render failed: {error}"));
            None
        }
    };
    if let Some(receipt) = &receipt {
        check_receipt(receipt, w, &mut failures);
    }
    let hashes = match h.audit(w, &out) {
        Ok(hashes) => Some(hashes),
        Err(error) => {
            failures.push(format!("output audit: {error}"));
            None
        }
    };
    if let Some(hashes) = &hashes {
        check_hashes(hashes, w, &mut failures);
    }
    if deletes.len() != 2 {
        failures.push(format!(
            "expected 2 targeted deletes, completed {}",
            deletes.len()
        ));
    }
    let distinct: BTreeSet<&str> = deletes
        .iter()
        .filter_map(|d| d.get("pod_id").and_then(Value::as_str))
        .collect();
    if distinct.len() != 2 {
        failures.push("targeted deletes did not address two distinct owned pods".to_owned());
    }
    let mut delete_absent = false;
    if !deleted_pods.is_empty() {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            match live_pods(h, p) {
                Ok(live) => {
                    if deleted_pods
                        .iter()
                        .all(|id| !live.iter().any(|pod| &pod.id == id))
                    {
                        delete_absent = true;
                        break;
                    }
                }
                Err(error) => failures.push(format!("post-delete pod audit: {error}")),
            }
            if Instant::now() >= deadline {
                break;
            }
            h.pause(Duration::from_millis(200))?;
        }
        if !delete_absent {
            failures.push("deleted pod IDs remained in the live provider list".to_owned());
        }
    }
    let receipt_peer = receipt
        .as_ref()
        .and_then(|r| receipt_u64(r, "peer_bytes_transferred"))
        .unwrap_or(0);
    let receipt_p2p = receipt
        .as_ref()
        .and_then(|r| receipt_u64(r, "p2p_saved_bytes"))
        .unwrap_or(0);
    let mut status_p2p = 0u64;
    let mut status_diag = None;
    if let Ok(snap) = h.status()
        && let Some(job) = snap["jobs"].as_array().and_then(|jobs| {
            jobs.iter().find(|j| {
                j["session"].as_str() == Some("chaos")
                    && j["total"].as_u64() == Some(u64::from(w.frames))
            })
        })
    {
        status_p2p = job["peer_bytes_transferred"]
            .as_u64()
            .unwrap_or(0)
            .max(job["p2p_saved_bytes"].as_u64().unwrap_or(0));
        status_diag = Some(format!(
            "attempted={}, succeeded={}, fallback_reasons={}",
            job["p2p_attempted"], job["p2p_succeeded"], job["p2p_fallback_reasons"]
        ));
    }
    let p2p_bytes = receipt_peer
        .max(receipt_p2p)
        .max(obs.max_job_peer_bytes)
        .max(obs.max_job_p2p_saved_bytes)
        .max(obs.max_link_p2p_bytes)
        .max(status_p2p);
    if p2p_bytes == 0 {
        match status_diag {
            Some(diag) => failures.push(format!("no peer-to-peer bytes were observed ({diag})")),
            None => failures.push("no peer-to-peer bytes were observed".to_owned()),
        }
    }
    let drop_summary: Vec<String> = deletes
        .iter()
        .enumerate()
        .map(|(i, d)| match d.get("drop_s").and_then(Value::as_f64) {
            Some(s) => format!("d{}={s:.3}s", i + 1),
            None => format!("d{}=unobserved", i + 1),
        })
        .collect();
    ensure!(
        failures.is_empty(),
        "F4 loss failed (p2p_bytes={p2p_bytes}, drops=[{}]): {}",
        drop_summary.join(", "),
        failures.join("; ")
    );
    Ok(json!({
        "success": true,
        "provider": p.name,
        "workload": w.name,
        "prewarm": prewarm,
        "prewarm_dry_run": dry,
        "deletes": deletes,
        "deletes_absent_from_provider": delete_absent,
        "p2p_bytes": p2p_bytes,
        "receipt_peer_bytes": receipt_peer,
        "receipt_p2p_saved_bytes": receipt_p2p,
        "watch": obs.json(),
        "receipt": receipt.as_ref().map(receipt_summary),
        "frames_audited": hashes.as_ref().map(|h| h.len()),
        "sha256": hashes,
    }))
}

/// F11 succeeds as soon as no owned pods and no local ledger liability remain.
/// Concurrent pods spawned by unrelated sessions are reported in `unrelated_live`
/// instead of aborting cleanup.
fn cleanup_is_clean(owned_live: usize, ledger_remaining: usize) -> bool {
    owned_live == 0 && ledger_remaining == 0
}

fn unrelated_live_ids(
    live: &[Pod],
    baseline: &BTreeSet<String>,
    is_owned: impl Fn(&Pod) -> bool,
) -> Vec<String> {
    live.iter()
        .filter(|pod| !is_owned(pod) && !baseline.contains(&pod.id))
        .map(|pod| pod.id.clone())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f11_cleanup_ignores_unrelated_concurrent_pods_and_logs_them() {
        let baseline = BTreeSet::from(["preexisting-1".to_owned()]);
        let live = vec![
            Pod {
                id: "preexisting-1".into(),
                name: "other-old".into(),
            },
            Pod {
                id: "concurrent-5090".into(),
                name: "ba-other-session".into(),
            },
        ];
        let owned: Vec<&Pod> = live.iter().filter(|p| p.id == "owned-1").collect();
        assert!(cleanup_is_clean(owned.len(), 0));
        assert_eq!(
            unrelated_live_ids(&live, &baseline, |p| p.id == "owned-1"),
            vec!["concurrent-5090".to_owned()]
        );
        // Any remaining owned pod or ledger row still fails F11.
        assert!(!cleanup_is_clean(1, 0));
        assert!(!cleanup_is_clean(0, 1));
        assert!(!cleanup_is_clean(2, 3));
    }

    #[test]
    fn runpod_terminate_accepts_null_and_rejects_errors() {
        assert!(runpod_terminate_confirmed(
            &json!({"data": {"podTerminate": null}})
        ));
        assert!(runpod_terminate_confirmed(
            &json!({"data": {"podTerminate": true}})
        ));
        assert!(runpod_terminate_confirmed(
            &json!({"data": {"podTerminate": null}, "errors": []})
        ));
        assert!(runpod_terminate_confirmed(
            &json!({"data": {"podTerminate": null}, "errors": null})
        ));
        assert!(!runpod_terminate_confirmed(
            &json!({"errors": [{"message": "pod not found"}]})
        ));
        assert!(!runpod_terminate_confirmed(
            &json!({"data": {"podTerminate": null}, "errors": [{"message": "denied"}]})
        ));
        assert!(!runpod_terminate_confirmed(
            &json!({"data": {"podTerminate": false}})
        ));
        assert!(!runpod_terminate_confirmed(&json!({"data": {}})));
        assert!(!runpod_terminate_confirmed(&json!({"data": null})));
    }

    #[test]
    fn f4_defers_first_delete_while_siblings_stage() {
        assert!(should_defer_first_delete(0, true, 0, 2, 24));
        assert!(!should_defer_first_delete(0, false, 0, 2, 24));
        assert!(!should_defer_first_delete(0, true, 32_768, 2, 24));
        assert!(!should_defer_first_delete(1, true, 0, 2, 24));
        assert!(!should_defer_first_delete(0, true, 0, 12, 24));
    }

    #[test]
    fn f4_drop_latency_separates_orchestrator_sla_from_broker_reaction() {
        // RunPod async podTerminate taking ~29s with immediate broker drop passes.
        assert_eq!(evaluate_drop_latency(1, 29.268, 0.0, 16_000_000), None);
        assert_eq!(evaluate_drop_latency(2, 12.5, 0.4, 16_000_000), None);

        // Exceeding cloud orchestrator SLA fails and includes telemetry.
        let slow_cloud = evaluate_drop_latency(1, 95.25, 0.1, 42_000).unwrap();
        assert!(slow_cloud.contains("95.250s"));
        assert!(slow_cloud.contains("p2p_bytes=42000"));

        // Slow broker reaction after node disconnect/expiry fails and includes telemetry.
        let slow_broker = evaluate_drop_latency(1, 10.0, 2.5, 12_345).unwrap();
        assert!(slow_broker.contains("2.500s"));
        assert!(slow_broker.contains("drop_s=10.000s"));
        assert!(slow_broker.contains("p2p_bytes=12345"));

        // Node disconnect/expiry classification keeps live & reconnecting nodes alive.
        assert!(!node_is_gone_or_dead("rendering", "healthy"));
        assert!(!node_is_gone_or_dead("idle", "healthy"));
        assert!(!node_is_gone_or_dead("reconnecting", "unknown"));
        assert!(node_is_gone_or_dead("reconnecting", "terminated"));
        assert!(node_is_gone_or_dead("offline", "healthy"));
        assert!(node_is_gone_or_dead("disconnected", "unknown"));
    }
}
