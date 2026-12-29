//! Raw cloud provider & pod controller (RunPod REST v2 and custom HTTPS/HTTP providers)
//! with zero arbitrary SKU or pod-count ceilings.
use crate::farm::types::{
    BA_FARM_POD_BUSY, BA_FARM_POD_IDLE, BA_FARM_POD_PENDING, BA_FARM_POD_RETIRING,
    BA_FARM_POD_RUNNING, BA_FARM_POD_TERMINATED, BA_FARM_POD_UNHEALTHY, BaFarmCloudPod, BaHash32,
    alloc_cstr,
};
use anyhow::{Context, Result, anyhow, bail, ensure};
use ba_farm::{
    Id,
    broker::{
        Home,
        telemetry::{Costs, Pod as TelemetryPod},
    },
    iroh::EndpointAddr,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    sync::Mutex,
    time::{Duration, Instant},
};
use ureq::http::{Request, header};

#[derive(Clone, Debug)]
pub(crate) struct ProviderConfig {
    pub name: String,
    pub api_origin: String,
    pub api_key: String,
    pub worker_image: String,
    pub network_volume_id: String,
    pub volume_mount_path: String,
    pub budget_cap_micro_usd: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct PodRecord {
    pub pod_id: String,
    pub provider: String,
    pub name: String,
    pub gpu_sku: String,
    pub region: String,
    pub network_volume_id: String,
    pub worker_image: String,
    pub gpu_count: u32,
    pub state: u32,
    pub rate_micro_usd_hr: u64,
    pub uptime_s: u64,
    pub peer_id: [u8; 32],
}

impl PodRecord {
    pub(crate) fn into_abi(self) -> BaFarmCloudPod {
        BaFarmCloudPod {
            pod_id: alloc_cstr(&self.pod_id),
            provider: alloc_cstr(&self.provider),
            name: alloc_cstr(&self.name),
            gpu_sku: alloc_cstr(&self.gpu_sku),
            region: alloc_cstr(&self.region),
            network_volume_id: alloc_cstr(&self.network_volume_id),
            worker_image: alloc_cstr(&self.worker_image),
            gpu_count: self.gpu_count,
            state: self.state,
            rate_micro_usd_hr: self.rate_micro_usd_hr,
            uptime_s: self.uptime_s,
            peer_id: BaHash32 {
                bytes: self.peer_id,
            },
        }
    }
}

struct TrackedPod {
    record: PodRecord,
    invite_id: Id,
    launched_at: Instant,
    max_lifetime_s: u64,
}

pub(crate) struct ScaleRequest {
    pub provider: String,
    pub gpu_sku: String,
    pub count: u32,
    pub gpus_per_pod: u32,
    pub regions: Vec<String>,
    pub network_volume_id: Option<String>,
    pub volume_mount_path: Option<String>,
    pub worker_image: Option<String>,
    pub disk_gb: u32,
    pub max_lifetime_s: u32,
    pub budget_cap_micro_usd: u64,
}

pub(crate) struct CloudController {
    providers: BTreeMap<String, ProviderConfig>,
    pods: Mutex<BTreeMap<String, TrackedPod>>,
}

impl CloudController {
    pub(crate) fn new(list: Vec<ProviderConfig>) -> Result<Self> {
        let mut providers = BTreeMap::new();
        for p in list {
            ensure!(!p.name.is_empty(), "cloud provider name must not be empty");
            ensure!(
                p.api_origin.starts_with("https://") || p.api_origin.starts_with("http://"),
                "cloud provider api_origin must start with https:// or http://"
            );
            ensure!(
                providers.insert(p.name.clone(), p).is_none(),
                "duplicate cloud provider name"
            );
        }
        Ok(Self {
            providers,
            pods: Mutex::new(BTreeMap::new()),
        })
    }

    fn http_json(
        origin: &str,
        api_key: &str,
        method: &str,
        path: &str,
        body: Option<&Value>,
    ) -> Result<(u16, Value)> {
        let https_only = origin.starts_with("https://");
        let agent = ureq::Agent::config_builder()
            .https_only(https_only)
            .proxy(None)
            .max_redirects(0)
            .http_status_as_error(false)
            .timeout_connect(Some(Duration::from_secs(10)))
            .timeout_global(Some(Duration::from_secs(30)))
            .build()
            .new_agent();

        let url = format!("{}{path}", origin.trim_end_matches('/'));
        let mut builder = Request::builder()
            .method(method)
            .uri(&url)
            .header(header::ACCEPT, "application/json");
        if !api_key.is_empty() {
            builder = builder.header(header::AUTHORIZATION, format!("Bearer {api_key}"));
        }
        let resp = if let Some(payload) = body {
            let encoded = serde_json::to_vec(payload)?;
            let req = builder
                .header(header::CONTENT_TYPE, "application/json")
                .body(encoded)
                .map_err(|e| anyhow!("build HTTP request: {e}"))?;
            agent
                .run(req)
                .map_err(|e| anyhow!("cloud provider HTTP request failed: {e}"))?
        } else {
            let req = builder
                .body(())
                .map_err(|e| anyhow!("build HTTP request: {e}"))?;
            agent
                .run(req)
                .map_err(|e| anyhow!("cloud provider HTTP request failed: {e}"))?
        };
        let status = resp.status().as_u16();
        let bytes = resp
            .into_body()
            .read_to_vec()
            .map_err(|e| anyhow!("read cloud provider response: {e}"))?;
        let parsed = if bytes.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(&bytes).unwrap_or(Value::Null)
        };
        Ok((status, parsed))
    }

    pub(crate) fn scale(
        &self,
        home: &Home,
        session: &str,
        generation: Id,
        home_addr: EndpointAddr,
        req: ScaleRequest,
    ) -> Result<()> {
        let provider = self
            .providers
            .get(&req.provider)
            .with_context(|| format!("unconfigured cloud provider '{}'", req.provider))?;
        ensure!(!req.gpu_sku.is_empty(), "gpu_sku must not be empty");
        if req.count == 0 {
            return Ok(());
        }
        let gpus_per_pod = req.gpus_per_pod.max(1);
        let lifetime_s = u64::from(req.max_lifetime_s);
        let image = req
            .worker_image
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| provider.worker_image.clone());
        ensure!(
            !image.is_empty(),
            "worker_image required in scale_desc or provider config"
        );
        let volume_id = req
            .network_volume_id
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| provider.network_volume_id.clone());
        let volume_mount = req
            .volume_mount_path
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| {
                if provider.volume_mount_path.is_empty() {
                    "/runpod-volume".to_owned()
                } else {
                    provider.volume_mount_path.clone()
                }
            });
        let disk_gb = if req.disk_gb == 0 { 50 } else { req.disk_gb };

        // Optional budget check before spawning pods when caller or provider set a nonzero cap.
        let current_hourly: u64 = self
            .pods
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .filter(|p| {
                p.record.provider == provider.name && p.record.state != BA_FARM_POD_TERMINATED
            })
            .map(|p| p.record.rate_micro_usd_hr)
            .fold(0u64, u64::saturating_add);
        if provider.budget_cap_micro_usd > 0 && current_hourly >= provider.budget_cap_micro_usd {
            bail!("provider hourly budget cap reached");
        }

        for idx in 0..req.count {
            let (invite_id, join_token) =
                home.invite_unbounded(session, generation, home_addr.clone(), lifetime_s)?;
            let tag = format!("ba-ffi-{}-{idx}", &hex::encode(invite_id)[..12]);
            let mut env_map = serde_json::Map::new();
            env_map.insert("BAKU_JOIN_TOKEN".into(), Value::String(join_token));
            if !volume_id.is_empty() {
                env_map.insert(
                    "BAKU_SHARED_CACHE_DIR".into(),
                    Value::String(format!("{volume_mount}/baku-cas")),
                );
            }
            let mut create_body = json!({
                "name": tag,
                "image": image,
                "gpu": {
                    "id": req.gpu_sku,
                    "count": gpus_per_pod,
                },
                "cloud": "SECURE",
                "disk": disk_gb,
                "ports": [],
                "env": env_map,
                "restarts": {
                    "policy": "NEVER",
                    "terminateOnExit": true,
                },
            });
            if !req.regions.is_empty() {
                create_body["dataCenterIds"] = json!(req.regions);
            }
            if !volume_id.is_empty() {
                create_body["networkVolumeId"] = Value::String(volume_id.clone());
                create_body["volumeMountPath"] = Value::String(volume_mount.clone());
            }

            let (status, resp) = match Self::http_json(
                &provider.api_origin,
                &provider.api_key,
                "POST",
                "/v2/pods",
                Some(&create_body),
            ) {
                Ok(pair) => pair,
                Err(err) => {
                    let _ = home.revoke(&hex::encode(invite_id));
                    return Err(err);
                }
            };
            if !(200..=299).contains(&status) {
                let _ = home.revoke(&hex::encode(invite_id));
                bail!("cloud provider POST /v2/pods failed with HTTP {status}");
            }
            let pod_id = resp["id"]
                .as_str()
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| format!("pod-{}", hex::encode(invite_id)));
            let cost_usd_hr = resp["cost"]
                .as_f64()
                .or_else(|| resp["costPerHr"].as_f64())
                .unwrap_or(0.0);
            let rate_micro = if cost_usd_hr.is_finite() && cost_usd_hr > 0.0 {
                (cost_usd_hr * 1_000_000.0).round() as u64
            } else {
                0
            };

            if req.budget_cap_micro_usd > 0 {
                let projected =
                    current_hourly.saturating_add(rate_micro.saturating_mul(u64::from(idx + 1)));
                if projected > req.budget_cap_micro_usd {
                    let _ = Self::http_json(
                        &provider.api_origin,
                        &provider.api_key,
                        "DELETE",
                        &format!("/v2/pods/{pod_id}"),
                        None,
                    );
                    let _ = home.revoke(&hex::encode(invite_id));
                    bail!(
                        "cloud scale exceeds budget_cap_micro_usd ({} > {})",
                        projected,
                        req.budget_cap_micro_usd
                    );
                }
            }

            let region = resp["dataCenterId"]
                .as_str()
                .map(str::to_owned)
                .or_else(|| req.regions.first().cloned())
                .unwrap_or_default();

            let record = PodRecord {
                pod_id: pod_id.clone(),
                provider: provider.name.clone(),
                name: tag,
                gpu_sku: req.gpu_sku.clone(),
                region,
                network_volume_id: volume_id.clone(),
                worker_image: image.clone(),
                gpu_count: gpus_per_pod,
                state: map_pod_status(resp["status"].as_str().unwrap_or("PENDING")),
                rate_micro_usd_hr: rate_micro,
                uptime_s: 0,
                peer_id: [0; 32],
            };
            self.pods.lock().unwrap_or_else(|e| e.into_inner()).insert(
                pod_id,
                TrackedPod {
                    record,
                    invite_id,
                    launched_at: Instant::now(),
                    max_lifetime_s: lifetime_s,
                },
            );
        }
        self.sync_home_costs(home);
        Ok(())
    }

    pub(crate) fn list_pods(
        &self,
        home: &Home,
        session: &str,
        generation: Id,
        provider_filter: Option<&str>,
    ) -> Result<Vec<PodRecord>> {
        let targets: Vec<ProviderConfig> = match provider_filter {
            Some(name) => vec![
                self.providers
                    .get(name)
                    .cloned()
                    .with_context(|| format!("unconfigured cloud provider '{name}'"))?,
            ],
            None => self.providers.values().cloned().collect(),
        };

        let paired = home.paired_cloud_members(session, generation);
        let mut grant_to_peer = BTreeMap::new();
        for (peer, grant) in paired {
            grant_to_peer.insert(grant, *peer.as_bytes());
        }
        let raw_peers = home.raw_peers();

        let mut merged: BTreeMap<String, PodRecord> = BTreeMap::new();
        {
            let mut tracked = self.pods.lock().unwrap_or_else(|e| e.into_inner());
            for (pod_id, entry) in tracked.iter_mut() {
                if provider_filter.is_some_and(|f| f != entry.record.provider) {
                    continue;
                }
                entry.record.uptime_s = entry.launched_at.elapsed().as_secs();
                if let Some(&peer_bytes) = grant_to_peer.get(&entry.invite_id) {
                    entry.record.peer_id = peer_bytes;
                    if let Some(rp) = raw_peers.iter().find(|p| p.id == peer_bytes) {
                        entry.record.state = match rp.state {
                            "rendering" | "staging" | "calibrating" => BA_FARM_POD_BUSY,
                            s if ba_protocol::farm::remote_run::RemoteRunStage::is_active_worker_state(s) => {
                                BA_FARM_POD_BUSY
                            }
                            "idle" => BA_FARM_POD_IDLE,
                            "draining" => BA_FARM_POD_RETIRING,
                            _ => entry.record.state,
                        };
                    }
                }
                merged.insert(pod_id.clone(), entry.record.clone());
            }
        }

        for p in &targets {
            let (status, resp) =
                Self::http_json(&p.api_origin, &p.api_key, "GET", "/v2/pods", None)?;
            ensure!(
                (200..=299).contains(&status),
                "cloud provider GET /v2/pods failed with HTTP {status}"
            );
            let rows = resp["pods"]
                .as_array()
                .or_else(|| resp.as_array())
                .cloned()
                .unwrap_or_default();
            for row in rows {
                let Some(id) = row["id"].as_str().filter(|s| !s.is_empty()) else {
                    continue;
                };
                let remote_state = map_pod_status(row["status"].as_str().unwrap_or("RUNNING"));
                if let Some(existing) = merged.get_mut(id) {
                    if matches!(remote_state, BA_FARM_POD_TERMINATED | BA_FARM_POD_UNHEALTHY)
                        || existing.peer_id == [0; 32]
                    {
                        existing.state = remote_state;
                    }
                    if let Some(cost) = row["cost"].as_f64().or_else(|| row["costPerHr"].as_f64())
                        && cost.is_finite()
                        && cost > 0.0
                    {
                        existing.rate_micro_usd_hr = (cost * 1_000_000.0).round() as u64;
                    }
                } else {
                    let gpu_sku = row["gpu"]["id"]
                        .as_str()
                        .or_else(|| row["gpuTypeId"].as_str())
                        .unwrap_or("")
                        .to_owned();
                    let gpu_count = row["gpu"]["count"]
                        .as_u64()
                        .or_else(|| row["gpuCount"].as_u64())
                        .unwrap_or(1) as u32;
                    let cost = row["cost"]
                        .as_f64()
                        .or_else(|| row["costPerHr"].as_f64())
                        .unwrap_or(0.0);
                    let rate_micro = if cost.is_finite() && cost > 0.0 {
                        (cost * 1_000_000.0).round() as u64
                    } else {
                        0
                    };
                    merged.insert(
                        id.to_owned(),
                        PodRecord {
                            pod_id: id.to_owned(),
                            provider: p.name.clone(),
                            name: row["name"].as_str().unwrap_or("").to_owned(),
                            gpu_sku,
                            region: row["dataCenterId"].as_str().unwrap_or("").to_owned(),
                            network_volume_id: row["networkVolumeId"]
                                .as_str()
                                .unwrap_or("")
                                .to_owned(),
                            worker_image: row["image"]
                                .as_str()
                                .or_else(|| row["imageName"].as_str())
                                .unwrap_or("")
                                .to_owned(),
                            gpu_count,
                            state: remote_state,
                            rate_micro_usd_hr: rate_micro,
                            uptime_s: row["uptimeSeconds"].as_u64().unwrap_or(0),
                            peer_id: [0; 32],
                        },
                    );
                }
            }
        }
        Ok(merged.into_values().collect())
    }

    pub(crate) fn terminate(
        &self,
        home: &Home,
        provider_filter: Option<&str>,
        pod_id: Option<&str>,
    ) -> Result<()> {
        if let Some(id) = pod_id {
            let provider = match provider_filter {
                Some(name) => self
                    .providers
                    .get(name)
                    .cloned()
                    .with_context(|| format!("unconfigured cloud provider '{name}'"))?,
                None => {
                    let tracked_prov = self
                        .pods
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .get(id)
                        .map(|t| t.record.provider.clone());
                    match tracked_prov.and_then(|n| self.providers.get(&n).cloned()) {
                        Some(p) => p,
                        None if self.providers.len() == 1 => {
                            self.providers.values().next().unwrap().clone()
                        }
                        None => bail!("specify provider to terminate pod '{id}'"),
                    }
                }
            };
            let (status, _) = Self::http_json(
                &provider.api_origin,
                &provider.api_key,
                "DELETE",
                &format!("/v2/pods/{id}"),
                None,
            )?;
            ensure!(
                (200..=299).contains(&status) || status == 404,
                "cloud provider DELETE /v2/pods/{id} failed with HTTP {status}"
            );
            let removed = self
                .pods
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(id);
            if let Some(entry) = removed {
                let _ = home.revoke(&hex::encode(entry.invite_id));
            }
            self.sync_home_costs(home);
            return Ok(());
        }

        // Terminate ALL pods for `provider_filter` (or across all configured providers).
        let targets: Vec<ProviderConfig> = match provider_filter {
            Some(name) => vec![
                self.providers
                    .get(name)
                    .cloned()
                    .with_context(|| format!("unconfigured cloud provider '{name}'"))?,
            ],
            None => self.providers.values().cloned().collect(),
        };
        for p in &targets {
            let mut ids_to_delete: Vec<String> = {
                let tracked = self.pods.lock().unwrap_or_else(|e| e.into_inner());
                tracked
                    .iter()
                    .filter(|(_, t)| t.record.provider == p.name)
                    .map(|(k, _)| k.clone())
                    .collect()
            };
            if let Ok((200..=299, resp)) =
                Self::http_json(&p.api_origin, &p.api_key, "GET", "/v2/pods", None)
                && let Some(rows) = resp["pods"].as_array().or_else(|| resp.as_array())
            {
                for row in rows {
                    if let Some(id) = row["id"].as_str().filter(|s| !s.is_empty())
                        && !ids_to_delete.iter().any(|existing| existing == id)
                    {
                        ids_to_delete.push(id.to_owned());
                    }
                }
            }
            for id in ids_to_delete {
                let (status, _) = Self::http_json(
                    &p.api_origin,
                    &p.api_key,
                    "DELETE",
                    &format!("/v2/pods/{id}"),
                    None,
                )?;
                ensure!(
                    (200..=299).contains(&status) || status == 404,
                    "cloud provider DELETE /v2/pods/{id} failed with HTTP {status}"
                );
                let removed = self
                    .pods
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&id);
                if let Some(entry) = removed {
                    let _ = home.revoke(&hex::encode(entry.invite_id));
                }
            }
        }
        self.sync_home_costs(home);
        Ok(())
    }

    pub(crate) fn shutdown_all(&self, home: &Home) {
        let _ = self.terminate(home, None, None);
    }

    fn sync_home_costs(&self, home: &Home) {
        let tracked = self.pods.lock().unwrap_or_else(|e| e.into_inner());
        let mut costs = Costs::default();
        for entry in tracked.values() {
            if entry.record.state == BA_FARM_POD_TERMINATED {
                continue;
            }
            costs.hourly = costs.hourly.saturating_add(entry.record.rate_micro_usd_hr);
            let elapsed_s = entry.launched_at.elapsed().as_secs();
            let ttl = if entry.max_lifetime_s == 0 {
                0
            } else {
                entry.max_lifetime_s.saturating_sub(elapsed_s)
            };
            costs.pods.insert(
                hex::encode(entry.invite_id),
                TelemetryPod {
                    instance_id: entry.record.pod_id.clone(),
                    provider: entry.record.provider.clone(),
                    preset: entry.record.gpu_sku.clone(),
                    hourly: entry.record.rate_micro_usd_hr,
                    ttl,
                    retiring: entry.record.state == BA_FARM_POD_RETIRING,
                },
            );
        }
        home.update_costs(costs);
    }
}

fn map_pod_status(status: &str) -> u32 {
    match status.to_ascii_uppercase().as_str() {
        "CREATED" | "PENDING" | "PULLING" | "STARTING" => BA_FARM_POD_PENDING,
        "RUNNING" => BA_FARM_POD_RUNNING,
        "IDLE" => BA_FARM_POD_IDLE,
        "BUSY" => BA_FARM_POD_BUSY,
        "STOPPING" | "RETIRING" => BA_FARM_POD_RETIRING,
        "EXITED" | "DEAD" | "FAILED" | "ERROR" => BA_FARM_POD_UNHEALTHY,
        "TERMINATED" | "STOPPED" => BA_FARM_POD_TERMINATED,
        _ => BA_FARM_POD_RUNNING,
    }
}
