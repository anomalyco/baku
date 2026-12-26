//! Raw, zero-arbitrary-limits Farm C ABI (`ba_farm_*` + `ba_bytes_free`).
//! Exposes `ba-farm` Home, Worker, local broker IPC (`watch.sock`/`control.sock` + `.cap`),
//! waitable event streams, multi-worker `.blend` & `BSG1` job scheduling, raw BLAKE3 CAS
//! mesh blob staging, and cloud pod control directly to C and Blood callers.

mod cas_mesh;
mod cloud;
mod ipc;
mod renderer;
pub mod types;

pub use types::*;

use crate::{
    BaStatus, Failure, Result, bad_handle, boundary, engine, invalid, io, pointer, set_thread_error,
};
use anyhow::{Context as _, anyhow};
use ba_farm::{
    CancellationToken, Device, Hash, Id, Product, Recipe,
    broker::{Cohort, Event, Home},
    endpoint::Network,
    home::Server,
    iroh::{EndpointAddr, EndpointId, protocol::Router},
    store::{Config as StoreConfig, Store},
    trust::{Role, Trust},
    worker::Worker,
};
use ba_protocol::farm::RunSpec;
use cas_mesh::{CAS_RAW_ALPN, CasMeshHandler};
use cloud::{CloudController, PodRecord, ProviderConfig, ScaleRequest};
use ipc::{
    BrokerClient, LocalBrokerServer, WireEndpointInfo, WireFrameEvent, WireJobStatus, WirePeer,
    WireSubmit,
};
use renderer::{
    FfiRenderer, WILDCARD_FRAME, format_verified_frame, pack_blend_payload, pack_bsg1_sequence,
};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    ffi::{c_char, c_void},
    fs,
    path::{Path, PathBuf},
    ptr,
    sync::{
        Arc, Condvar, LazyLock, Mutex, RwLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

const DEFAULT_SESSION: &str = "ffi";
static FFI_ABI_TAG: LazyLock<Hash> =
    LazyLock::new(|| *blake3::hash(b"baku/ffi/farm-abi/1").as_bytes());

static RUNTIME: LazyLock<tokio::runtime::Runtime> = LazyLock::new(|| {
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .thread_name("ba-ffi-farm")
        .build()
        .expect("initialize ba-ffi farm runtime")
});

/// Run an async future onto `RUNTIME` safely whether called from a plain C/Blood thread
/// or from inside an existing Tokio executor thread.
pub(crate) fn block_on<F>(fut: F) -> F::Output
where
    F: std::future::Future + Send,
    F::Output: Send,
{
    if tokio::runtime::Handle::try_current().is_err() {
        RUNTIME.block_on(fut)
    } else {
        std::thread::scope(|s| {
            s.spawn(|| RUNTIME.block_on(fut))
                .join()
                .expect("farm block_on")
        })
    }
}

fn cohort_for(device: Device) -> Cohort {
    Cohort {
        abi: *FFI_ABI_TAG,
        profile: ba_farm::sha256(device.backend().as_bytes()),
        device,
    }
}

fn all_cohorts(primary: Device) -> Vec<Cohort> {
    let mut list = Vec::with_capacity(6);
    for dev in [
        Device::Cpu,
        Device::Optix,
        Device::Cuda,
        Device::Hip,
        Device::Oneapi,
        Device::Metal,
    ] {
        if dev != primary {
            list.push(cohort_for(dev));
        }
    }
    list.push(cohort_for(primary));
    list
}

fn format_endpoint_addr(addr: &EndpointAddr) -> String {
    let mut parts = vec![addr.id.to_string()];
    for ip in addr.ip_addrs() {
        parts.push(ip.to_string());
    }
    for relay in addr.relay_urls() {
        parts.push(relay.to_string());
    }
    parts.join(",")
}

struct JobProgress {
    state: u32,
    total_frames: u64,
    completed_frames: u64,
    verified_frames: u64,
    failed_frames: u64,
    home_frames: u64,
    p2p_bytes: u64,
    active_workers: u32,
    error: Option<String>,
    events: Vec<WireFrameEvent>,
    frame_files: HashMap<i32, PathBuf>,
}

struct JobEntry {
    job_id: BaFarmJob,
    run_id: Id,
    started_at: Instant,
    cancel: CancellationToken,
    store_dir: PathBuf,
    progress: Mutex<JobProgress>,
    cv: Condvar,
    task: Mutex<Option<tokio::task::JoinHandle<()>>>,
}

#[derive(Clone)]
struct IpcEndpoints {
    watch_sock: PathBuf,
    control_sock: PathBuf,
    cap_path: PathBuf,
    auth_token: [u8; 32],
}

pub(crate) struct HomeBackend {
    pub home: Home,
    pub cas: Arc<Store>,
    pub hub: Arc<EventHub>,
    pub cloud: CloudController,
    pub session: String,
    pub generation: Id,
    pub device: Device,
    pub cpu_threads: u32,
    pub runtime_dir: PathBuf,
    pub local_renderer: Option<Arc<FfiRenderer>>,
    pub live_pids: Arc<Mutex<HashSet<u32>>>,
    server: Mutex<Option<Server>>,
    ipc_paths: Mutex<Option<IpcEndpoints>>,
    jobs: RwLock<HashMap<BaFarmJob, Arc<JobEntry>>>,
    next_job_id: AtomicU64,
    observer_stop: CancellationToken,
    observer_task: Mutex<Option<tokio::task::JoinHandle<()>>>,
}

impl HomeBackend {
    pub(crate) fn current_addr(&self) -> anyhow::Result<EndpointAddr> {
        let guard = self.server.lock().unwrap_or_else(|e| e.into_inner());
        let srv = guard.as_ref().context("Home server is shut down")?;
        srv.address()
    }

    pub(crate) fn current_endpoint(&self) -> anyhow::Result<ba_farm::iroh::Endpoint> {
        let guard = self.server.lock().unwrap_or_else(|e| e.into_inner());
        let srv = guard.as_ref().context("Home server is shut down")?;
        Ok(srv.endpoint())
    }

    pub(crate) fn current_port(&self) -> u16 {
        let guard = self.server.lock().unwrap_or_else(|e| e.into_inner());
        guard.as_ref().and_then(|s| s.port().ok()).unwrap_or(0)
    }

    pub(crate) fn issue_invite_bytes(
        &self,
        worker_id: Option<[u8; 32]>,
        lifetime_s: u64,
    ) -> anyhow::Result<Vec<u8>> {
        let addr = self.current_addr()?;
        let ttl = if lifetime_s == 0 { 300 } else { lifetime_s };
        if let Some(raw_worker) = worker_id {
            let peer = EndpointId::from_bytes(&raw_worker)
                .map_err(|e| anyhow!("invalid worker EndpointId: {e}"))?;
            let invite = self
                .home
                .host(peer, self.generation, addr)?
                .ok_or_else(|| anyhow!("worker already hosted for this generation"))?;
            Ok(invite.encode().into_bytes())
        } else {
            let (_, encoded) = self.home.invite_unbounded(
                &self.session,
                self.generation,
                addr,
                ttl.min(86_400),
            )?;
            Ok(encoded.into_bytes())
        }
    }

    pub(crate) fn wire_endpoint_info(&self) -> anyhow::Result<WireEndpointInfo> {
        let id = self.home.id();
        let addr = self.current_addr()?;
        let port = self.current_port();
        let (_, ticket) =
            self.home
                .invite_unbounded(&self.session, self.generation, addr.clone(), 3600)?;
        let IpcEndpoints {
            watch_sock,
            control_sock: ctrl_sock,
            cap_path,
            auth_token,
        } = self
            .ipc_paths
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .unwrap_or(IpcEndpoints {
                watch_sock: PathBuf::new(),
                control_sock: PathBuf::new(),
                cap_path: PathBuf::new(),
                auth_token: [0; 32],
            });
        Ok(WireEndpointInfo {
            node_id: *id.as_bytes(),
            node_id_hex: id.to_string(),
            endpoint_addr: format_endpoint_addr(&addr),
            bound_port: port,
            role: BA_FARM_ROLE_HOME as u16,
            flags: 1,
            runtime_dir: self.runtime_dir.to_string_lossy().into_owned(),
            watch_sock_path: watch_sock.to_string_lossy().into_owned(),
            control_sock_path: ctrl_sock.to_string_lossy().into_owned(),
            cap_path: cap_path.to_string_lossy().into_owned(),
            auth_token,
            invite_ticket: ticket,
        })
    }

    pub(crate) fn collect_wire_peers(&self) -> Vec<WirePeer> {
        let raw_peers = self.home.raw_peers();
        let mut out = Vec::with_capacity(1 + raw_peers.len());
        let home_id = self.home.id();
        let active_home_jobs = self
            .jobs
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .filter(|j| {
                let p = j.progress.lock().unwrap_or_else(|e| e.into_inner());
                p.state == BA_FARM_JOB_RUNNING && self.local_renderer.is_some()
            })
            .count() as u32;
        out.push(WirePeer {
            peer_id: *home_id.as_bytes(),
            abi_tag: *FFI_ABI_TAG,
            peer_id_hex: home_id.to_string(),
            hostname: "home".into(),
            gpu_name: self.device.backend().into(),
            provider: String::new(),
            role: BA_FARM_ROLE_HOME,
            state: if active_home_jobs > 0 {
                BA_FARM_PEER_BUSY
            } else {
                BA_FARM_PEER_IDLE
            },
            device: device_to_abi(self.device),
            cpu_threads: self.cpu_threads,
            vram_mib: 0,
            rtt_ms: 0.0,
            active_leases: active_home_jobs,
            cache_used_bytes: 0,
            cache_hit_bytes: 0,
        });
        for p in raw_peers {
            let role = if p.is_cloud {
                BA_FARM_ROLE_CLOUD_WORKER
            } else {
                BA_FARM_ROLE_LAN_WORKER
            };
            let gpu_name = p
                .native_gpu
                .unwrap_or_else(|| p.device.backend().to_owned());
            let host = if p.hostname.is_empty() {
                hex::encode(&p.id[..4])
            } else {
                p.hostname
            };
            out.push(WirePeer {
                peer_id: p.id,
                abi_tag: p.abi,
                peer_id_hex: hex::encode(p.id),
                hostname: host,
                gpu_name,
                provider: p.provider,
                role,
                state: peer_state_from_str(p.state, p.refused),
                device: device_to_abi(p.device),
                cpu_threads: 0,
                vram_mib: 0,
                rtt_ms: p.rtt_us.map(|us| (us as f64) / 1000.0).unwrap_or(0.0),
                active_leases: p.active_leases,
                cache_used_bytes: p.cache_used_bytes,
                cache_hit_bytes: p.cache_hit_bytes,
            });
        }
        out
    }

    pub(crate) fn cas_has(&self, hash: &[u8; 32]) -> anyhow::Result<bool> {
        let endpoint = self.current_endpoint()?;
        let peers = self.home.live_peer_addrs();
        let cas = self.cas.clone();
        let target = *hash;
        block_on(async move {
            if cas.has_raw(&target).await? {
                return Ok(true);
            }
            if !peers.is_empty() && cas_mesh::remote_has(&endpoint, &peers, &target).await {
                return Ok(true);
            }
            Ok(false)
        })
    }

    pub(crate) fn cas_get(&self, hash: &[u8; 32]) -> anyhow::Result<Option<Vec<u8>>> {
        let endpoint = self.current_endpoint()?;
        let peers = self.home.live_peer_addrs();
        let cas = self.cas.clone();
        let target = *hash;
        block_on(async move {
            if let Some(bytes) = cas.get_raw(&target).await? {
                return Ok(Some(bytes));
            }
            if !peers.is_empty() {
                return cas_mesh::remote_get_and_promote(&cas, &endpoint, &peers, &target).await;
            }
            Ok(None)
        })
    }

    pub(crate) fn submit_prepared(self: &Arc<Self>, req: WireSubmit) -> anyhow::Result<BaFarmJob> {
        let device = device_from_abi(req.device).map_err(|(_, m)| anyhow!("{m}"))?;
        let calibration =
            calibration_from_abi(req.calibration_mode).map_err(|(_, m)| anyhow!("{m}"))?;
        let recipe = Recipe {
            product: Product::Sequence,
            device,
            width: req.width,
            height: req.height,
            percentage: 100,
            samples: req.samples,
        };
        anyhow::ensure!(
            recipe.dimensions().is_some(),
            "invalid render dimensions or sample count"
        );
        anyhow::ensure!(
            !req.frames.is_empty() && u32::try_from(req.frames.len()).is_ok(),
            "frame list must be non-empty"
        );
        let chunk_size = if req.chunk_size == 0 {
            1
        } else {
            req.chunk_size.min(64)
        };
        let total_frames = req.frames.len() as u64;
        let run_spec = RunSpec {
            worker: None,
            calibration,
            session: self.session.clone(),
            job: None,
            recipe,
            frames: req.frames,
            chunk_size,
            extensions: Default::default(),
        };

        let paired_cloud = self
            .home
            .paired_cloud_members(&self.session, self.generation);
        if req.force_cloud && paired_cloud.is_empty() {
            anyhow::bail!("force_cloud requested but no cloud workers are paired");
        }
        let lan_enabled = !req.force_cloud;
        let skip_home = req.cloud_only || req.force_cloud || self.local_renderer.is_none();
        let cloud_members = (!paired_cloud.is_empty()).then_some(paired_cloud);

        if let Some(ref out_dir) = req.output_dir {
            fs::create_dir_all(out_dir)?;
        }

        let payload_bytes = Arc::new(req.payload);
        let payload_for_local = payload_bytes.clone();
        let mut run = self.home.start_raw(
            run_spec,
            self.generation,
            cloud_members,
            lan_enabled,
            skip_home,
            SharedVec(payload_bytes),
        )?;
        let run_id = run.id();
        let job_id = self.next_job_id.fetch_add(1, Ordering::Relaxed);
        let store_dir = self
            .runtime_dir
            .join("frame-store")
            .join(format!("job-{job_id}"));
        fs::create_dir_all(&store_dir)?;

        let entry = Arc::new(JobEntry {
            job_id,
            run_id,
            started_at: Instant::now(),
            cancel: CancellationToken::new(),
            store_dir: store_dir.clone(),
            progress: Mutex::new(JobProgress {
                state: BA_FARM_JOB_RUNNING,
                total_frames,
                completed_frames: 0,
                verified_frames: 0,
                failed_frames: 0,
                home_frames: 0,
                p2p_bytes: 0,
                active_workers: 0,
                error: None,
                events: Vec::new(),
                frame_files: HashMap::new(),
            }),
            cv: Condvar::new(),
            task: Mutex::new(None),
        });
        self.jobs
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(job_id, entry.clone());

        self.hub.emit(BaFarmWatchEvent {
            kind: BA_FARM_EVENT_JOB_PROGRESS,
            job_id,
            total_frames: u32::try_from(total_frames).unwrap_or(u32::MAX),
            timestamp_ms: now_ms(),
            ..Default::default()
        });

        let backend = self.clone();
        let entry_task = entry.clone();
        let output_format = req.output_format;
        let output_dir = req.output_dir.map(PathBuf::from);
        let handle = RUNTIME.spawn(async move {
            drive_job(
                backend,
                entry_task,
                &mut run,
                recipe,
                payload_for_local,
                output_format,
                output_dir,
            )
            .await;
        });
        *entry.task.lock().unwrap_or_else(|e| e.into_inner()) = Some(handle);
        Ok(job_id)
    }

    pub(crate) fn wire_job_status(&self, job_id: BaFarmJob) -> anyhow::Result<WireJobStatus> {
        let entry = self
            .jobs
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&job_id)
            .cloned()
            .ok_or_else(|| anyhow!("unknown job_id {job_id}"))?;
        let live = self.home.raw_run_status(entry.run_id);
        let p = entry.progress.lock().unwrap_or_else(|e| e.into_inner());
        let elapsed_ms = live
            .map(|l| l.elapsed_ms)
            .unwrap_or_else(|| entry.started_at.elapsed().as_millis() as u64);
        Ok(WireJobStatus {
            state: p.state,
            active_workers: live.map(|l| l.active_workers).unwrap_or(p.active_workers),
            total_frames: p.total_frames,
            completed_frames: p.completed_frames,
            verified_frames: p.verified_frames,
            failed_frames: p.failed_frames,
            in_flight_frames: live.map(|l| l.in_flight_frames).unwrap_or(0),
            home_frames: live.map(|l| l.home_frames).unwrap_or(p.home_frames),
            p2p_bytes: live.map(|l| l.p2p_bytes).unwrap_or(p.p2p_bytes),
            elapsed_ms,
            error: p.error.clone(),
        })
    }

    pub(crate) fn job_events_since(
        &self,
        job_id: BaFarmJob,
        cursor: usize,
    ) -> anyhow::Result<(WireJobStatus, Vec<WireFrameEvent>)> {
        let entry = self
            .jobs
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&job_id)
            .cloned()
            .ok_or_else(|| anyhow!("unknown job_id {job_id}"))?;
        let live = self.home.raw_run_status(entry.run_id);
        let p = entry.progress.lock().unwrap_or_else(|e| e.into_inner());
        let events = if cursor < p.events.len() {
            p.events[cursor..].iter().map(Clone::clone).collect()
        } else {
            Vec::new()
        };
        let status = WireJobStatus {
            state: p.state,
            active_workers: live.map(|l| l.active_workers).unwrap_or(p.active_workers),
            total_frames: p.total_frames,
            completed_frames: p.completed_frames,
            verified_frames: p.verified_frames,
            failed_frames: p.failed_frames,
            in_flight_frames: live.map(|l| l.in_flight_frames).unwrap_or(0),
            home_frames: live.map(|l| l.home_frames).unwrap_or(p.home_frames),
            p2p_bytes: live.map(|l| l.p2p_bytes).unwrap_or(p.p2p_bytes),
            elapsed_ms: live
                .map(|l| l.elapsed_ms)
                .unwrap_or_else(|| entry.started_at.elapsed().as_millis() as u64),
            error: p.error.clone(),
        };
        Ok((status, events))
    }

    pub(crate) fn wait_job(
        &self,
        job_id: BaFarmJob,
        timeout_ms: i64,
        on_frame: BaFarmFrameCallback,
        user_data: *mut c_void,
    ) -> anyhow::Result<(BaFarmJobStatus, Option<String>)> {
        let entry = self
            .jobs
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&job_id)
            .cloned()
            .ok_or_else(|| anyhow!("unknown job_id {job_id}"))?;
        let deadline =
            (timeout_ms >= 0).then(|| Instant::now() + Duration::from_millis(timeout_ms as u64));
        let mut cursor = 0usize;
        loop {
            let (batch, done_state, err_text) = {
                let mut p = entry.progress.lock().unwrap_or_else(|e| e.into_inner());
                while cursor == p.events.len()
                    && !matches!(
                        p.state,
                        BA_FARM_JOB_COMPLETED | BA_FARM_JOB_CANCELLED | BA_FARM_JOB_FAILED
                    )
                {
                    if let Some(dl) = deadline {
                        let Some(rem) = dl.checked_duration_since(Instant::now()) else {
                            break;
                        };
                        if rem.is_zero() {
                            break;
                        }
                        let (next_p, waited) = entry
                            .cv
                            .wait_timeout(p, rem)
                            .unwrap_or_else(|e| e.into_inner());
                        p = next_p;
                        if waited.timed_out() {
                            break;
                        }
                    } else {
                        p = entry.cv.wait(p).unwrap_or_else(|e| e.into_inner());
                    }
                }
                let slice: Vec<BaFarmFrameEvent> = p.events[cursor..]
                    .iter()
                    .map(WireFrameEvent::to_abi)
                    .collect();
                cursor += slice.len();
                (slice, p.state, p.error.clone())
            };

            if let Some(cb) = on_frame {
                for ev in &batch {
                    unsafe { cb(&raw const *ev, user_data) };
                }
            }

            if matches!(
                done_state,
                BA_FARM_JOB_COMPLETED | BA_FARM_JOB_CANCELLED | BA_FARM_JOB_FAILED
            ) {
                let status = self.wire_job_status(job_id)?.to_abi();
                return Ok((status, err_text));
            }
            if let Some(dl) = deadline
                && Instant::now() >= dl
            {
                let status = self.wire_job_status(job_id)?.to_abi();
                return Ok((status, None));
            }
        }
    }

    pub(crate) fn cancel_job(&self, job_id: BaFarmJob) -> anyhow::Result<()> {
        let entry = self
            .jobs
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&job_id)
            .cloned()
            .ok_or_else(|| anyhow!("unknown job_id {job_id}"))?;
        entry.cancel.cancel();
        self.home.cancel(entry.run_id);
        {
            let mut p = entry.progress.lock().unwrap_or_else(|e| e.into_inner());
            if !matches!(p.state, BA_FARM_JOB_COMPLETED | BA_FARM_JOB_FAILED) {
                p.state = BA_FARM_JOB_CANCELLED;
            }
            entry.cv.notify_all();
        }
        self.hub.emit(BaFarmWatchEvent {
            kind: BA_FARM_EVENT_LEASE_RECLAIMED,
            job_id,
            timestamp_ms: now_ms(),
            ..Default::default()
        });
        Ok(())
    }

    pub(crate) fn read_job_frame(&self, job_id: BaFarmJob, frame: i32) -> anyhow::Result<Vec<u8>> {
        let entry = self
            .jobs
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&job_id)
            .cloned()
            .ok_or_else(|| anyhow!("unknown job_id {job_id}"))?;
        let path = {
            let p = entry.progress.lock().unwrap_or_else(|e| e.into_inner());
            p.frame_files
                .get(&frame)
                .cloned()
                .ok_or_else(|| anyhow!("frame {frame} is not available in job {job_id}"))?
        };
        Ok(fs::read(path)?)
    }

    pub(crate) fn cloud_list(&self, provider: Option<&str>) -> anyhow::Result<Vec<PodRecord>> {
        self.cloud
            .list_pods(&self.home, &self.session, self.generation, provider)
    }

    pub(crate) fn cloud_scale(&self, req: ScaleRequest) -> anyhow::Result<()> {
        let addr = self.current_addr()?;
        self.cloud
            .scale(&self.home, &self.session, self.generation, addr, req)
    }

    pub(crate) fn cloud_terminate(
        &self,
        provider: Option<&str>,
        pod_id: Option<&str>,
    ) -> anyhow::Result<()> {
        self.cloud.terminate(&self.home, provider, pod_id)
    }
}

impl Clone for WireFrameEvent {
    fn clone(&self) -> Self {
        Self {
            job_id: self.job_id,
            frame: self.frame,
            ordinal: self.ordinal,
            worker_id: self.worker_id,
            sha256: self.sha256,
            byte_len: self.byte_len,
            elapsed_ms: self.elapsed_ms,
            verified_frames: self.verified_frames,
            total_frames: self.total_frames,
        }
    }
}

struct SharedVec(Arc<Vec<u8>>);
impl AsRef<[u8]> for SharedVec {
    fn as_ref(&self) -> &[u8] {
        self.0.as_slice()
    }
}

async fn drive_job(
    backend: Arc<HomeBackend>,
    entry: Arc<JobEntry>,
    run: &mut ba_farm::broker::RunHandle,
    recipe: Recipe,
    local_payload: Arc<Vec<u8>>,
    output_format: u8,
    output_dir: Option<PathBuf>,
) {
    let mut local_temp: Option<Arc<tempfile::TempPath>> = None;
    loop {
        let next_ev = tokio::select! {
            biased;
            _ = entry.cancel.cancelled() => {
                run.cancel();
                break;
            }
            ev = run.next() => ev,
        };
        match next_ev {
            Ok(Event::Render { attempt, unit }) => {
                backend.hub.emit(BaFarmWatchEvent {
                    kind: BA_FARM_EVENT_LEASE_GRANTED,
                    job_id: entry.job_id,
                    peer_id: BaHash32 {
                        bytes: *backend.home.id().as_bytes(),
                    },
                    frame: unit.frame,
                    total_frames: u32::try_from(entry.started_at.elapsed().as_millis())
                        .unwrap_or(0),
                    timestamp_ms: now_ms(),
                    ..Default::default()
                });
                let Some(ref renderer) = backend.local_renderer else {
                    run.cancel();
                    fail_job(
                        &backend,
                        &entry,
                        "local render requested without local_worker",
                    );
                    return;
                };
                if local_temp.is_none() {
                    let mut tmp = match tempfile::NamedTempFile::new_in(&entry.store_dir) {
                        Ok(f) => f,
                        Err(e) => {
                            run.cancel();
                            fail_job(&backend, &entry, &format!("stage local scene: {e}"));
                            return;
                        }
                    };
                    if let Err(e) = std::io::Write::write_all(&mut tmp, &local_payload) {
                        run.cancel();
                        fail_job(&backend, &entry, &format!("write local scene: {e}"));
                        return;
                    }
                    local_temp = Some(Arc::new(tmp.into_temp_path()));
                }
                let t0 = Instant::now();
                let res = renderer
                    .render_direct(
                        local_temp.as_ref().unwrap().clone(),
                        recipe,
                        unit,
                        entry.cancel.clone(),
                    )
                    .await;
                match res {
                    Ok(png) => {
                        let ms = t0.elapsed().as_millis() as u64;
                        if let Err(e) = run.rendered(attempt, unit, png, ms).await {
                            if !entry.cancel.is_cancelled() {
                                fail_job(&backend, &entry, &format!("commit local frame: {e:#}"));
                            }
                            return;
                        }
                    }
                    Err(_) if entry.cancel.is_cancelled() => break,
                    Err(reason) => {
                        run.cancel();
                        fail_job(
                            &backend,
                            &entry,
                            &format!("local render failed with code {}", reason.code()),
                        );
                        return;
                    }
                }
            }
            Ok(Event::Verified {
                unit,
                png,
                elapsed_ms,
                done,
            }) => {
                let (formatted, ext) = match format_verified_frame(&png, output_format) {
                    Ok(pair) => pair,
                    Err(e) => {
                        run.cancel();
                        fail_job(&backend, &entry, &format!("encode output frame: {e:#}"));
                        return;
                    }
                };
                let sha = ba_farm::sha256(&formatted);
                let frame_store_path = entry.store_dir.join(format!("frame_{}.bin", unit.frame));
                if let Err(e) = fs::write(&frame_store_path, &formatted) {
                    run.cancel();
                    fail_job(&backend, &entry, &format!("persist frame store: {e}"));
                    return;
                }
                if let Some(ref out_dir) = output_dir {
                    let fname = if (0..=9999).contains(&unit.frame) {
                        format!("frame_{:04}.{ext}", unit.frame)
                    } else {
                        format!("frame_{}.{ext}", unit.frame)
                    };
                    let out_path = out_dir.join(fname);
                    if let Err(e) = fs::write(&out_path, &formatted) {
                        run.cancel();
                        fail_job(&backend, &entry, &format!("write output frame: {e}"));
                        return;
                    }
                }

                let live = backend.home.raw_run_status(entry.run_id);
                let total_frames = {
                    let mut p = entry.progress.lock().unwrap_or_else(|e| e.into_inner());
                    p.completed_frames = u64::from(done);
                    p.verified_frames = u64::from(done);
                    if let Some(l) = live {
                        p.home_frames = l.home_frames;
                        p.p2p_bytes = l.p2p_bytes;
                        p.active_workers = l.active_workers;
                    }
                    let total = p.total_frames;
                    p.frame_files.insert(unit.frame, frame_store_path);
                    p.events.push(WireFrameEvent {
                        job_id: entry.job_id,
                        frame: unit.frame,
                        ordinal: unit.ordinal,
                        worker_id: *backend.home.id().as_bytes(),
                        sha256: sha,
                        byte_len: formatted.len() as u64,
                        elapsed_ms,
                        verified_frames: u64::from(done),
                        total_frames: total,
                    });
                    entry.cv.notify_all();
                    total
                };

                backend.hub.emit(BaFarmWatchEvent {
                    kind: BA_FARM_EVENT_FRAME_VERIFIED,
                    job_id: entry.job_id,
                    frame: unit.frame,
                    completed_frames: done,
                    total_frames: u32::try_from(total_frames).unwrap_or(u32::MAX),
                    elapsed_ms,
                    payload_bytes: formatted.len() as u64,
                    timestamp_ms: now_ms(),
                    ..Default::default()
                });
                backend.hub.emit(BaFarmWatchEvent {
                    kind: BA_FARM_EVENT_JOB_PROGRESS,
                    job_id: entry.job_id,
                    frame: unit.frame,
                    completed_frames: done,
                    total_frames: u32::try_from(total_frames).unwrap_or(u32::MAX),
                    elapsed_ms: entry.started_at.elapsed().as_millis() as u64,
                    payload_bytes: formatted.len() as u64,
                    timestamp_ms: now_ms(),
                    ..Default::default()
                });
            }
            Ok(Event::Complete) => {
                let live = backend.home.raw_run_status(entry.run_id);
                let (done, total) = {
                    let mut p = entry.progress.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(l) = live {
                        p.home_frames = l.home_frames;
                        p.p2p_bytes = l.p2p_bytes;
                        p.active_workers = l.active_workers;
                    }
                    p.completed_frames = p.total_frames;
                    p.verified_frames = p.total_frames;
                    p.state = BA_FARM_JOB_COMPLETED;
                    entry.cv.notify_all();
                    (p.verified_frames, p.total_frames)
                };
                backend.hub.emit(BaFarmWatchEvent {
                    kind: BA_FARM_EVENT_JOB_PROGRESS,
                    job_id: entry.job_id,
                    completed_frames: u32::try_from(done).unwrap_or(u32::MAX),
                    total_frames: u32::try_from(total).unwrap_or(u32::MAX),
                    elapsed_ms: entry.started_at.elapsed().as_millis() as u64,
                    timestamp_ms: now_ms(),
                    ..Default::default()
                });
                return;
            }
            Err(err) => {
                if entry.cancel.is_cancelled() {
                    let mut p = entry.progress.lock().unwrap_or_else(|e| e.into_inner());
                    p.state = BA_FARM_JOB_CANCELLED;
                    entry.cv.notify_all();
                } else {
                    fail_job(&backend, &entry, &format!("{err:#}"));
                }
                return;
            }
        }
    }
    let mut p = entry.progress.lock().unwrap_or_else(|e| e.into_inner());
    if !matches!(p.state, BA_FARM_JOB_COMPLETED | BA_FARM_JOB_FAILED) {
        p.state = BA_FARM_JOB_CANCELLED;
    }
    entry.cv.notify_all();
}

fn fail_job(backend: &HomeBackend, entry: &JobEntry, msg: &str) {
    {
        let mut p = entry.progress.lock().unwrap_or_else(|e| e.into_inner());
        p.state = BA_FARM_JOB_FAILED;
        p.failed_frames = p.total_frames.saturating_sub(p.verified_frames).max(1);
        p.error = Some(msg.to_owned());
        entry.cv.notify_all();
    }
    backend.hub.emit(BaFarmWatchEvent {
        kind: BA_FARM_EVENT_ERROR,
        job_id: entry.job_id,
        error_code: 1,
        timestamp_ms: now_ms(),
        ..Default::default()
    });
}

struct HomeNode {
    backend: Arc<HomeBackend>,
    ipc: LocalBrokerServer,
    shutdown_done: AtomicBool,
    _temp_dir: Option<tempfile::TempDir>,
}

impl HomeNode {
    fn shutdown(&self) {
        if self.shutdown_done.swap(true, Ordering::SeqCst) {
            return;
        }
        self.backend.observer_stop.cancel();
        self.ipc.shutdown();
        self.backend.cloud.shutdown_all(&self.backend.home);

        let jobs: Vec<Arc<JobEntry>> = self
            .backend
            .jobs
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .cloned()
            .collect();
        for job in &jobs {
            job.cancel.cancel();
            self.backend.home.cancel(job.run_id);
            {
                let mut p = job.progress.lock().unwrap_or_else(|e| e.into_inner());
                if !matches!(p.state, BA_FARM_JOB_COMPLETED | BA_FARM_JOB_FAILED) {
                    p.state = BA_FARM_JOB_CANCELLED;
                }
                job.cv.notify_all();
            }
        }

        let obs = self
            .backend
            .observer_task
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        let server = self
            .backend
            .server
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        let local_renderer = self.backend.local_renderer.clone();
        let cas = self.backend.cas.clone();
        let job_tasks: Vec<_> = jobs
            .iter()
            .filter_map(|j| j.task.lock().unwrap_or_else(|e| e.into_inner()).take())
            .collect();

        block_on(async move {
            if let Some(t) = obs {
                let _ = t.await;
            }
            for jt in job_tasks {
                let _ = jt.await;
            }
            if let Some(r) = local_renderer {
                use ba_farm::worker::Renderer as _;
                r.retire().await;
            }
            if let Some(srv) = server {
                let _ = srv.shutdown().await;
            }
            let _ = cas.close().await;
        });
        self.backend.hub.close_all();
    }
}

impl Drop for HomeNode {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct WorkerNode {
    worker: Arc<Worker<FfiRenderer>>,
    network: Network,
    cpu_threads: u32,
    runtime_dir: PathBuf,
    hub: Arc<EventHub>,
    live_pids: Arc<Mutex<HashSet<u32>>>,
    router: Mutex<Option<Router>>,
    serve_stop: CancellationToken,
    serve_task: Mutex<Option<tokio::task::JoinHandle<()>>>,
    shutdown_done: AtomicBool,
    _temp_dir: Option<tempfile::TempDir>,
}

impl WorkerNode {
    fn shutdown(&self) {
        if self.shutdown_done.swap(true, Ordering::SeqCst) {
            return;
        }
        self.serve_stop.cancel();
        let router = self.router.lock().unwrap_or_else(|e| e.into_inner()).take();
        let task = self
            .serve_task
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        let worker = self.worker.clone();
        block_on(async move {
            let _ = worker.shutdown().await;
            if let Some(r) = router {
                let _ = r.shutdown().await;
            }
            if let Some(t) = task {
                let _ = t.await;
            }
        });
        self.hub.close_all();
    }
}

impl Drop for WorkerNode {
    fn drop(&mut self) {
        self.shutdown();
    }
}

enum FarmNode {
    Home(HomeNode),
    Worker(WorkerNode),
    Client(BrokerClient),
}

impl FarmNode {
    fn shutdown(&self) {
        match self {
            Self::Home(h) => h.shutdown(),
            Self::Worker(w) => w.shutdown(),
            Self::Client(c) => c.shutdown(),
        }
    }
}

static NEXT_HANDLE: AtomicU64 = AtomicU64::new(1);
static FARMS: LazyLock<RwLock<HashMap<u64, Arc<FarmNode>>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));
static WATCHES: LazyLock<RwLock<HashMap<u64, Arc<WatchSubscriber>>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

fn next_handle() -> Result<u64> {
    NEXT_HANDLE
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1))
        .map_err(|_| engine("farm handle space exhausted"))
}

fn insert_farm(node: FarmNode) -> Result<BaFarm> {
    let id = next_handle()?;
    FARMS
        .write()
        .map_err(|_| engine("farm table poisoned"))?
        .insert(id, Arc::new(node));
    Ok(id)
}

fn get_farm(id: BaFarm) -> Result<Arc<FarmNode>> {
    FARMS
        .read()
        .map_err(|_| engine("farm table poisoned"))?
        .get(&id)
        .cloned()
        .ok_or_else(bad_handle)
}

fn remove_farm(id: BaFarm) -> Result<Arc<FarmNode>> {
    FARMS
        .write()
        .map_err(|_| engine("farm table poisoned"))?
        .remove(&id)
        .ok_or_else(bad_handle)
}

fn insert_watch(sub: Arc<WatchSubscriber>) -> Result<BaFarmWatch> {
    let id = next_handle()?;
    WATCHES
        .write()
        .map_err(|_| engine("watch table poisoned"))?
        .insert(id, sub);
    Ok(id)
}

fn get_watch(id: BaFarmWatch) -> Result<Arc<WatchSubscriber>> {
    WATCHES
        .read()
        .map_err(|_| engine("watch table poisoned"))?
        .get(&id)
        .cloned()
        .ok_or_else(bad_handle)
}

fn remove_watch(id: BaFarmWatch) -> Result<Arc<WatchSubscriber>> {
    WATCHES
        .write()
        .map_err(|_| engine("watch table poisoned"))?
        .remove(&id)
        .ok_or_else(bad_handle)
}

/// Test/diagnostic helper returning active child renderer PIDs owned by `farm`.
pub fn active_child_pids(farm: BaFarm) -> Vec<u32> {
    let Ok(node) = get_farm(farm) else {
        return Vec::new();
    };
    let set = match &*node {
        FarmNode::Home(h) => &h.backend.live_pids,
        FarmNode::Worker(w) => &w.live_pids,
        FarmNode::Client(_) => return Vec::new(),
    };
    set.lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .copied()
        .collect()
}

fn store_config(budget_bytes: u64, shared_dir: Option<String>) -> StoreConfig {
    let mut cfg = StoreConfig::default();
    if budget_bytes > 0 {
        cfg.budget = budget_bytes.max(u64::from(ba_farm::manifest::CHUNK_SIZE));
    }
    if let Some(dir) = shared_dir {
        cfg.shared_cache_dir = Some(PathBuf::from(dir));
    }
    cfg
}

fn prepare_runtime_dir(
    requested: Option<String>,
    prefix: &str,
) -> Result<(PathBuf, Option<tempfile::TempDir>)> {
    match requested {
        Some(path) => {
            let p = PathBuf::from(path);
            fs::create_dir_all(&p).map_err(io)?;
            Ok((p, None))
        }
        None => {
            let tmp = tempfile::Builder::new()
                .prefix(prefix)
                .tempdir()
                .map_err(io)?;
            let p = tmp.path().to_path_buf();
            Ok((p, Some(tmp)))
        }
    }
}

fn spawn_home_peer_observer(
    home: Home,
    hub: Arc<EventHub>,
    stop: CancellationToken,
) -> tokio::task::JoinHandle<()> {
    RUNTIME.spawn(async move {
        let mut prev: BTreeMap<[u8; 32], u32> = BTreeMap::new();
        loop {
            tokio::select! {
                biased;
                _ = stop.cancelled() => break,
                _ = home.telemetry_changed() => {}
            }
            if stop.is_cancelled() {
                break;
            }
            let peers = home.raw_peers();
            let mut cur = BTreeMap::new();
            for p in peers {
                if p.state == "offline" && !prev.contains_key(&p.id) {
                    continue;
                }
                let st = peer_state_from_str(p.state, p.refused);
                cur.insert(p.id, st);
                match prev.get(&p.id) {
                    None => hub.emit(BaFarmWatchEvent {
                        kind: BA_FARM_EVENT_PEER_JOINED,
                        peer_state: st,
                        peer_id: BaHash32 { bytes: p.id },
                        timestamp_ms: now_ms(),
                        ..Default::default()
                    }),
                    Some(&old) if old != st => {
                        let kind = if st == BA_FARM_PEER_OFFLINE {
                            BA_FARM_EVENT_PEER_LEFT
                        } else if old == BA_FARM_PEER_OFFLINE {
                            BA_FARM_EVENT_PEER_JOINED
                        } else {
                            BA_FARM_EVENT_PEER_STATE_CHANGED
                        };
                        hub.emit(BaFarmWatchEvent {
                            kind,
                            peer_state: st,
                            peer_id: BaHash32 { bytes: p.id },
                            timestamp_ms: now_ms(),
                            ..Default::default()
                        });
                    }
                    _ => {}
                }
            }
            for (&old_id, &old_st) in &prev {
                if !cur.contains_key(&old_id) && old_st != BA_FARM_PEER_OFFLINE {
                    hub.emit(BaFarmWatchEvent {
                        kind: BA_FARM_EVENT_PEER_LEFT,
                        peer_state: BA_FARM_PEER_OFFLINE,
                        peer_id: BaHash32 { bytes: old_id },
                        timestamp_ms: now_ms(),
                        ..Default::default()
                    });
                }
            }
            prev = cur;
        }
    })
}

/* =========================================================================
 * 1. Node & Broker Handle Lifecycle
 * ========================================================================= */

/// # Safety
/// See `include/baku.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_farm_connect(
    runtime_dir: *const c_char,
    cap_path: *const c_char,
    out_farm: *mut BaFarm,
) -> BaStatus {
    boundary(|| {
        let out = pointer(out_farm)?;
        let dir = unsafe { opt_cstr(runtime_dir) }?;
        let cap = unsafe { opt_cstr(cap_path) }?;
        let client =
            BrokerClient::connect(dir, cap).map_err(|e| (BaStatus::Io, format!("{e:#}")))?;
        let id = insert_farm(FarmNode::Client(client))?;
        unsafe { out.write(id) };
        Ok(())
    })
}

/// # Safety
/// See `include/baku.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_farm_start_home(
    config: *const BaFarmHomeConfig,
    out_farm: *mut BaFarm,
) -> BaStatus {
    boundary(|| {
        let out = pointer(out_farm)?;
        let cfg = unsafe { pointer(config.cast_mut())?.read() };
        let req_dir = unsafe { opt_cstr(cfg.runtime_dir) }?;
        let shared_dir = unsafe { opt_cstr(cfg.shared_cache_dir) }?;
        let worker_bin = unsafe { opt_cstr(cfg.worker_binary) }?;
        let device = device_from_abi(cfg.device)?;
        let cpu_threads = host_cpu_threads(cfg.cpu_threads);

        let mut providers = Vec::new();
        if cfg.cloud_provider_count > 0 {
            if cfg.cloud_providers.is_null() {
                return Err(invalid("cloud_providers is NULL with nonzero count"));
            }
            pointer(cfg.cloud_providers.cast_mut())?;
            let slice = unsafe {
                std::slice::from_raw_parts(cfg.cloud_providers, cfg.cloud_provider_count)
            };
            for item in slice {
                let name = unsafe { req_cstr(item.name, "cloud provider name") }?;
                let kind = unsafe { opt_cstr(item.kind) }?.unwrap_or_else(|| "runpod".into());
                let api_origin = match unsafe { opt_cstr(item.api_origin) }? {
                    Some(o) => o,
                    None if kind.eq_ignore_ascii_case("runpod") => {
                        "https://api.runpod.io".to_owned()
                    }
                    None => return Err(invalid("missing cloud provider api_origin")),
                };
                let api_key = match unsafe { opt_cstr(item.api_key) }? {
                    Some(k) => k,
                    None => match unsafe { opt_cstr(item.api_key_env) }? {
                        Some(var) => std::env::var(&var).unwrap_or_default(),
                        None => String::new(),
                    },
                };
                providers.push(ProviderConfig {
                    name,
                    api_origin,
                    api_key,
                    worker_image: unsafe { opt_cstr(item.worker_image) }?.unwrap_or_default(),
                    network_volume_id: unsafe { opt_cstr(item.network_volume_id) }?
                        .unwrap_or_default(),
                    volume_mount_path: unsafe { opt_cstr(item.volume_mount_path) }?
                        .unwrap_or_else(|| "/runpod-volume".into()),
                    budget_cap_micro_usd: item.budget_cap_micro_usd,
                });
            }
        }
        let cloud = CloudController::new(providers).map_err(|e| invalid(&format!("{e:#}")))?;

        let (runtime_dir, temp_dir) = prepare_runtime_dir(req_dir, "ba-ffi-home-")?;
        let loopback = cfg.loopback_only != 0;
        let network = Network {
            loopback,
            relay: !loopback && cfg.enable_relay != 0,
            mdns: !loopback && cfg.enable_mdns != 0,
        };
        let generation: Id = ba_farm::random();
        let live_pids = Arc::new(Mutex::new(HashSet::new()));
        let local_renderer = if cfg.local_worker != 0 {
            let spool = runtime_dir.join("local-spool");
            fs::create_dir_all(&spool).map_err(io)?;
            Some(Arc::new(
                FfiRenderer::new(
                    worker_bin,
                    device.backend().to_owned(),
                    spool,
                    live_pids.clone(),
                )
                .map_err(|e| invalid(&format!("{e:#}")))?,
            ))
        } else {
            if let Some(ref explicit) = worker_bin
                && !Path::new(explicit).is_file()
            {
                return Err(invalid("worker_binary does not exist"));
            }
            None
        };

        let trust = Trust::open(&runtime_dir.join("trust"), Role::Home).map_err(engine)?;
        let runs_dir = runtime_dir.join("runs");
        fs::create_dir_all(&runs_dir).map_err(io)?;
        let expected_gen = generation;
        let home = Home::new(trust, runs_dir, all_cohorts(device))
            .map_err(engine)?
            .with_mixed_profiles(true)
            .with_mixed_gpu_profiles(true)
            .with_mixed_gpu_abi(Some(*FFI_ABI_TAG))
            .with_generation_check(move |name, g| name == DEFAULT_SESSION && g == expected_gen)
            .with_document_check(move |name, g| name == DEFAULT_SESSION && g == expected_gen);

        let cas_dir = runtime_dir.join("cas");
        let cas_cfg = store_config(cfg.cache_budget_bytes, shared_dir);
        let home_for_listen = home.clone();
        let bind_port = cfg.bind_port;
        let (cas, server) = block_on(async move {
            let cas = Arc::new(Store::open_with(&cas_dir, cas_cfg).await?);
            let home_admit = home_for_listen.clone();
            let cas_handler =
                CasMeshHandler::new(cas.clone(), move |peer| home_admit.is_admitted_peer(peer));
            let server = home_for_listen
                .listen_with(network, bind_port, move |router| {
                    router.accept(CAS_RAW_ALPN, cas_handler)
                })
                .await?;
            Ok::<_, anyhow::Error>((cas, server))
        })
        .map_err(engine)?;

        let hub = Arc::new(EventHub::default());
        let observer_stop = CancellationToken::new();
        let obs_task = spawn_home_peer_observer(home.clone(), hub.clone(), observer_stop.clone());

        let backend = Arc::new(HomeBackend {
            home,
            cas,
            hub,
            cloud,
            session: DEFAULT_SESSION.to_owned(),
            generation,
            device,
            cpu_threads,
            runtime_dir: runtime_dir.clone(),
            local_renderer,
            live_pids,
            server: Mutex::new(Some(server)),
            ipc_paths: Mutex::new(None),
            jobs: RwLock::new(HashMap::new()),
            next_job_id: AtomicU64::new(1),
            observer_stop,
            observer_task: Mutex::new(Some(obs_task)),
        });

        let ipc = LocalBrokerServer::bind(&runtime_dir, backend.clone()).map_err(engine)?;
        *backend.ipc_paths.lock().unwrap_or_else(|e| e.into_inner()) = Some(IpcEndpoints {
            watch_sock: ipc.watch_sock.clone(),
            control_sock: ipc.control_sock.clone(),
            cap_path: ipc.cap_path.clone(),
            auth_token: ipc.auth_token,
        });

        let id = insert_farm(FarmNode::Home(HomeNode {
            backend,
            ipc,
            shutdown_done: AtomicBool::new(false),
            _temp_dir: temp_dir,
        }))?;
        unsafe { out.write(id) };
        Ok(())
    })
}

/// # Safety
/// See `include/baku.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_farm_start_worker(
    config: *const BaFarmWorkerConfig,
    out_worker: *mut BaFarmWorker,
) -> BaStatus {
    boundary(|| {
        let out = pointer(out_worker)?;
        let cfg = unsafe { pointer(config.cast_mut())?.read() };
        let req_dir = unsafe { opt_cstr(cfg.runtime_dir) }?;
        let hostname = unsafe { opt_cstr(cfg.hostname) }?.unwrap_or_else(|| "worker".into());
        let explicit_ticket = unsafe { opt_cstr(cfg.invite_ticket) }?;
        let shared_dir = unsafe { opt_cstr(cfg.shared_cache_dir) }?;
        let worker_bin = unsafe { opt_cstr(cfg.worker_binary) }?;
        let device = device_from_abi(cfg.device)?;
        let cpu_threads = host_cpu_threads(cfg.cpu_threads);

        let home_handle = if cfg.home_farm != 0 {
            Some(get_farm(cfg.home_farm)?)
        } else {
            None
        };

        let (runtime_dir, temp_dir) = prepare_runtime_dir(req_dir, "ba-ffi-worker-")?;
        let is_cloud_ticket = explicit_ticket
            .as_deref()
            .is_some_and(|t| t.trim().starts_with("bkt1_"));
        let loopback = cfg.loopback_only != 0;
        let network = Network {
            loopback,
            relay: !loopback && (cfg.enable_relay != 0 || is_cloud_ticket),
            mdns: !loopback && !is_cloud_ticket && cfg.enable_mdns != 0,
        };

        let live_pids = Arc::new(Mutex::new(HashSet::new()));
        let spool = runtime_dir.join("cas");
        fs::create_dir_all(&spool).map_err(io)?;
        let renderer = FfiRenderer::new(
            worker_bin,
            device.backend().to_owned(),
            spool.clone(),
            live_pids.clone(),
        )
        .map_err(|e| invalid(&format!("{e:#}")))?;

        let trust = Trust::open(&runtime_dir.join("trust"), Role::Worker).map_err(engine)?;
        let cas_cfg = store_config(cfg.cache_budget_bytes, shared_dir);

        let worker = block_on(async move {
            let w = Worker::bind_with_cache(
                trust,
                network,
                spool,
                cohort_for(device),
                renderer,
                cas_cfg,
            )
            .await?
            .with_hostname(hostname);
            Ok::<_, anyhow::Error>(Arc::new(w))
        })
        .map_err(engine)?;

        // Resolve ticket: explicit ticket, OR auto-issue LAN invite from `home_farm`, OR resume existing pairing.
        let resolved_ticket: Option<String> = match (explicit_ticket, home_handle) {
            (Some(t), _) => Some(t),
            (None, Some(hnode)) => {
                let wid = *worker.id().as_bytes();
                let bytes = match &*hnode {
                    FarmNode::Home(h) => h.backend.issue_invite_bytes(Some(wid), 300),
                    FarmNode::Client(c) => c.issue_invite(Some(wid), 300),
                    FarmNode::Worker(_) => {
                        Err(anyhow!("home_farm must be a Home or Broker handle"))
                    }
                }
                .map_err(engine)?;
                Some(String::from_utf8(bytes).map_err(engine)?)
            }
            (None, None) if worker.is_paired() => None,
            (None, None) => {
                return Err(invalid(
                    "provide invite_ticket or home_farm to pair a new worker",
                ));
            }
        };

        let worker_for_conn = worker.clone();
        let serve_stop = CancellationToken::new();
        let stop_for_task = serve_stop.clone();
        let (router, serve_task) = block_on(async move {
            let session = worker_for_conn.connect(resolved_ticket.as_deref()).await?;
            let w_admit = worker_for_conn.clone();
            let cas_handler = CasMeshHandler::new(worker_for_conn.store().clone(), move |peer| {
                w_admit.pinned_home() == Some(peer)
            });
            let router = worker_for_conn
                .seed_router()
                .accept(CAS_RAW_ALPN, cas_handler)
                .spawn();
            let w_serve = worker_for_conn.clone();
            let task = tokio::spawn(async move {
                tokio::select! {
                    biased;
                    _ = stop_for_task.cancelled() => {}
                    _ = w_serve.serve(session) => {}
                }
            });
            Ok::<_, anyhow::Error>((router, task))
        })
        .map_err(engine)?;

        let id = insert_farm(FarmNode::Worker(WorkerNode {
            worker,
            network,
            cpu_threads,
            runtime_dir,
            hub: Arc::new(EventHub::default()),
            live_pids,
            router: Mutex::new(Some(router)),
            serve_stop,
            serve_task: Mutex::new(Some(serve_task)),
            shutdown_done: AtomicBool::new(false),
            _temp_dir: temp_dir,
        }))?;
        unsafe { out.write(id) };
        Ok(())
    })
}

/// # Safety
/// See `include/baku.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_farm_endpoint_info(
    farm: BaFarm,
    out_info: *mut BaFarmEndpointInfo,
) -> BaStatus {
    boundary(|| {
        let out = pointer(out_info)?;
        let node = get_farm(farm)?;
        let info = match &*node {
            FarmNode::Home(h) => {
                let w = h.backend.wire_endpoint_info().map_err(engine)?;
                BaFarmEndpointInfo {
                    node_id: BaHash32 { bytes: w.node_id },
                    node_id_hex: alloc_cstr(&w.node_id_hex),
                    endpoint_addr: alloc_cstr(&w.endpoint_addr),
                    bound_port: w.bound_port,
                    role: w.role,
                    flags: w.flags,
                    runtime_dir: alloc_cstr(&w.runtime_dir),
                    watch_sock_path: alloc_cstr(&w.watch_sock_path),
                    control_sock_path: alloc_cstr(&w.control_sock_path),
                    cap_path: alloc_cstr(&w.cap_path),
                    auth_token: w.auth_token,
                    invite_ticket: alloc_cstr(&w.invite_ticket),
                }
            }
            FarmNode::Worker(w) => {
                let ep = w.worker.endpoint();
                let id = ep.id();
                let addr_str = w
                    .network
                    .address(&ep)
                    .map(|a| format_endpoint_addr(&a))
                    .unwrap_or_else(|_| id.to_string());
                let port = ep
                    .bound_sockets()
                    .into_iter()
                    .find(|s| s.is_ipv4())
                    .map(|s| s.port())
                    .unwrap_or(0);
                let role = if w.worker.is_paired() {
                    BA_FARM_ROLE_LAN_WORKER
                } else {
                    BA_FARM_ROLE_CLOUD_WORKER
                };
                BaFarmEndpointInfo {
                    node_id: BaHash32 {
                        bytes: *id.as_bytes(),
                    },
                    node_id_hex: alloc_cstr(&id.to_string()),
                    endpoint_addr: alloc_cstr(&addr_str),
                    bound_port: port,
                    role: role as u16,
                    flags: u32::from(w.worker.pinned_home().is_some()),
                    runtime_dir: alloc_cstr(&w.runtime_dir.to_string_lossy()),
                    watch_sock_path: alloc_cstr(""),
                    control_sock_path: alloc_cstr(""),
                    cap_path: alloc_cstr(""),
                    auth_token: [0; 32],
                    invite_ticket: alloc_cstr(""),
                }
            }
            FarmNode::Client(c) => c.endpoint_info().map_err(engine)?,
        };
        unsafe { out.write(info) };
        Ok(())
    })
}

/// # Safety
/// See `include/baku.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_farm_endpoint_info_free(info: *mut BaFarmEndpointInfo) -> BaStatus {
    boundary(|| {
        let slot = pointer(info)?;
        let cur = unsafe { slot.read() };
        unsafe {
            slot.write(BaFarmEndpointInfo::default());
            free_cstr(cur.node_id_hex);
            free_cstr(cur.endpoint_addr);
            free_cstr(cur.runtime_dir);
            free_cstr(cur.watch_sock_path);
            free_cstr(cur.control_sock_path);
            free_cstr(cur.cap_path);
            free_cstr(cur.invite_ticket);
        }
        Ok(())
    })
}

/// # Safety
/// See `include/baku.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_farm_issue_invite(
    farm: BaFarm,
    worker_node_id: *const BaHash32,
    lifetime_s: u64,
    out_ticket: *mut BaBytes,
) -> BaStatus {
    boundary(|| {
        let out = pointer(out_ticket)?;
        let worker_id = if worker_node_id.is_null() {
            None
        } else {
            Some(unsafe { pointer(worker_node_id.cast_mut())?.read().bytes })
        };
        let node = get_farm(farm)?;
        let ticket = match &*node {
            FarmNode::Home(h) => h
                .backend
                .issue_invite_bytes(worker_id, lifetime_s)
                .map_err(engine)?,
            FarmNode::Client(c) => c.issue_invite(worker_id, lifetime_s).map_err(engine)?,
            FarmNode::Worker(_) => return Err(invalid("only a Home or Broker can issue invites")),
        };
        unsafe { out.write(BaBytes::from_vec(ticket)) };
        Ok(())
    })
}

/// # Safety
/// See `include/baku.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_farm_shutdown(farm: BaFarm) -> BaStatus {
    boundary(|| {
        let node = get_farm(farm)?;
        node.shutdown();
        Ok(())
    })
}

/// # Safety
/// See `include/baku.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_farm_free(farm: BaFarm) -> BaStatus {
    boundary(|| {
        let node = remove_farm(farm)?;
        node.shutdown();
        drop(node);
        Ok(())
    })
}

/* =========================================================================
 * 2. Raw Peer Roster & Waitable Watch Stream
 * ========================================================================= */

/// # Safety
/// See `include/baku.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_farm_peers(
    farm: BaFarm,
    out_peers: *mut *mut BaFarmPeer,
    out_count: *mut usize,
) -> BaStatus {
    boundary(|| {
        let out_p = pointer(out_peers)?;
        let out_n = pointer(out_count)?;
        let node = get_farm(farm)?;
        let peers: Vec<BaFarmPeer> = match &*node {
            FarmNode::Home(h) => h
                .backend
                .collect_wire_peers()
                .into_iter()
                .map(WirePeer::into_abi)
                .collect(),
            FarmNode::Worker(w) => {
                let st = w.worker.raw_state();
                let role = if w.worker.is_paired() {
                    BA_FARM_ROLE_LAN_WORKER
                } else {
                    BA_FARM_ROLE_CLOUD_WORKER
                };
                vec![BaFarmPeer {
                    peer_id: BaHash32 { bytes: st.id },
                    abi_tag: BaHash32 { bytes: st.abi },
                    peer_id_hex: alloc_cstr(&hex::encode(st.id)),
                    hostname: alloc_cstr(&st.hostname),
                    gpu_name: alloc_cstr(st.device.backend()),
                    provider: alloc_cstr(""),
                    role,
                    state: peer_state_from_str(st.state, st.refused),
                    device: device_to_abi(st.device),
                    cpu_threads: w.cpu_threads,
                    vram_mib: 0,
                    rtt_ms: st.rtt_us.map(|us| (us as f64) / 1000.0).unwrap_or(0.0),
                    active_leases: st.active_leases,
                    reserved: 0,
                    cache_used_bytes: 0,
                    cache_hit_bytes: st.cache_hit_bytes,
                }]
            }
            FarmNode::Client(c) => c.peers().map_err(engine)?,
        };
        if peers.is_empty() {
            unsafe {
                out_p.write(ptr::null_mut());
                out_n.write(0);
            }
        } else {
            let mut boxed = peers.into_boxed_slice();
            let len = boxed.len();
            let ptr = boxed.as_mut_ptr();
            std::mem::forget(boxed);
            unsafe {
                out_p.write(ptr);
                out_n.write(len);
            }
        }
        Ok(())
    })
}

/// # Safety
/// See `include/baku.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_farm_peers_free(peers: *mut BaFarmPeer, count: usize) -> BaStatus {
    boundary(|| {
        if peers.is_null() {
            if count != 0 {
                return Err(invalid("NULL peers pointer with nonzero count"));
            }
            return Ok(());
        }
        pointer(peers)?;
        if count == 0 || count > (isize::MAX as usize) / size_of::<BaFarmPeer>() {
            return Err(invalid("invalid peers count"));
        }
        unsafe {
            let boxed = Box::from_raw(ptr::slice_from_raw_parts_mut(peers, count));
            for item in boxed.iter() {
                free_cstr(item.peer_id_hex);
                free_cstr(item.hostname);
                free_cstr(item.gpu_name);
                free_cstr(item.provider);
            }
        }
        Ok(())
    })
}

/// # Safety
/// See `include/baku.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_farm_watch_open(farm: BaFarm, out_watch: *mut BaFarmWatch) -> BaStatus {
    boundary(|| {
        let out = pointer(out_watch)?;
        let node = get_farm(farm)?;
        let sub = match &*node {
            FarmNode::Home(h) => h.backend.hub.subscribe()?,
            FarmNode::Worker(w) => w.hub.subscribe()?,
            FarmNode::Client(c) => c.open_watch().map_err(engine)?,
        };
        let id = insert_watch(sub)?;
        unsafe { out.write(id) };
        Ok(())
    })
}

/// # Safety
/// See `include/baku.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_farm_watch_poll(
    watch: BaFarmWatch,
    timeout_ms: i64,
    out_event: *mut BaFarmWatchEvent,
) -> BaStatus {
    boundary(|| {
        let out = pointer(out_event)?;
        let sub = get_watch(watch)?;
        let ev = sub.poll(timeout_ms);
        unsafe { out.write(ev) };
        Ok(())
    })
}

/// Return a kernel-waitable file descriptor (Unix) or SOCKET (Windows), or `-1` on invalid handle.
#[unsafe(no_mangle)]
pub extern "C" fn ba_farm_watch_fd(watch: BaFarmWatch) -> i64 {
    std::panic::catch_unwind(|| match get_watch(watch) {
        Ok(sub) => {
            set_thread_error("");
            sub.raw_fd()
        }
        Err((_, msg)) => {
            set_thread_error(&msg);
            -1
        }
    })
    .unwrap_or_else(|_| {
        set_thread_error("engine panic");
        -1
    })
}

/// # Safety
/// See `include/baku.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_farm_watch_close(watch: BaFarmWatch) -> BaStatus {
    boundary(|| {
        let sub = remove_watch(watch)?;
        sub.close();
        Ok(())
    })
}

/* =========================================================================
 * 3. Raw Job Submission, Control & Frame Retrieval
 * ========================================================================= */

fn extract_frames(desc: &BaFarmSceneDesc) -> Result<Vec<i32>> {
    if !desc.frames.is_null() || desc.frame_count > 0 {
        if desc.frames.is_null() || desc.frame_count == 0 {
            return Err(invalid("frames pointer and frame_count must both be set"));
        }
        if desc.frame_count > (isize::MAX as usize) / size_of::<i32>()
            || u32::try_from(desc.frame_count).is_err()
        {
            return Err(invalid("frame_count exceeds representable range"));
        }
        let ptr = pointer(desc.frames.cast_mut())?;
        let slice = unsafe { std::slice::from_raw_parts(ptr.as_ptr(), desc.frame_count) };
        return Ok(slice.to_vec());
    }
    let step = if desc.frame_step == 0 {
        1
    } else {
        desc.frame_step
    };
    let mut frames = Vec::new();
    if step > 0 {
        if desc.frame_start > desc.frame_end {
            return Err(invalid(
                "frame_start exceeds frame_end with positive frame_step",
            ));
        }
        let mut cur = desc.frame_start;
        loop {
            frames.push(cur);
            if u32::try_from(frames.len()).is_err() {
                return Err(invalid(
                    "frame range exceeds representable u32 ordinal count",
                ));
            }
            match cur.checked_add(step) {
                Some(next) if next <= desc.frame_end => cur = next,
                _ => break,
            }
        }
    } else {
        if desc.frame_start < desc.frame_end {
            return Err(invalid(
                "frame_start is below frame_end with negative frame_step",
            ));
        }
        let mut cur = desc.frame_start;
        loop {
            frames.push(cur);
            if u32::try_from(frames.len()).is_err() {
                return Err(invalid(
                    "frame range exceeds representable u32 ordinal count",
                ));
            }
            match cur.checked_add(step) {
                Some(next) if next >= desc.frame_end => cur = next,
                _ => break,
            }
        }
    }
    if frames.is_empty() {
        return Err(invalid("empty frame sequence"));
    }
    Ok(frames)
}

unsafe fn extract_scene_payload(desc: &BaFarmSceneDesc) -> Result<Vec<u8>> {
    let blend_path = unsafe { opt_cstr(desc.blend_path) }?;
    let has_blend_mem = !desc.blend_data.is_null() || desc.blend_len > 0;
    let bsg_desc_path = unsafe { opt_cstr(desc.bsg_descriptor_path) }?;
    let bsg_arena_path = unsafe { opt_cstr(desc.bsg_arena_path) }?;
    let has_bsg_mem = !desc.bsg_descriptor.is_null()
        || desc.bsg_descriptor_len > 0
        || !desc.bsg_arena.is_null()
        || desc.bsg_arena_len > 0;
    let has_bsg_seq = !desc.bsg_frames.is_null() || desc.bsg_frame_count > 0;

    let has_blend = blend_path.is_some() || has_blend_mem;
    let has_single_bsg = bsg_desc_path.is_some() || bsg_arena_path.is_some() || has_bsg_mem;
    let sources = u8::from(has_blend) + u8::from(has_single_bsg) + u8::from(has_bsg_seq);
    if sources == 0 {
        return Err(invalid(
            "specify a .blend scene or a BSG1 snapshot/sequence",
        ));
    }
    if sources > 1 {
        return Err(invalid(
            "specify exactly one scene source (.blend, single BSG1, or bsg_frames)",
        ));
    }
    if desc.denoise > 1 {
        return Err(invalid("denoise must be 0 or 1"));
    }
    let denoise = desc.denoise != 0;

    if has_blend {
        if blend_path.is_some() && has_blend_mem {
            return Err(invalid("specify either blend_path or blend_data, not both"));
        }
        let bytes = if let Some(path) = blend_path {
            fs::read(path).map_err(io)?
        } else {
            if desc.blend_len == 0 {
                return Err(invalid("blend_len must be positive"));
            }
            unsafe { raw_slice(desc.blend_data, desc.blend_len) }?.to_vec()
        };
        return pack_blend_payload(bytes, denoise).map_err(|e| invalid(&format!("{e:#}")));
    }

    if has_single_bsg {
        let d_bytes = if let Some(p) = bsg_desc_path {
            fs::read(p).map_err(io)?
        } else {
            if desc.bsg_descriptor_len == 0 {
                return Err(invalid("missing BSG1 descriptor"));
            }
            unsafe { raw_slice(desc.bsg_descriptor, desc.bsg_descriptor_len) }?.to_vec()
        };
        let a_bytes = if let Some(p) = bsg_arena_path {
            fs::read(p).map_err(io)?
        } else if !desc.bsg_arena.is_null() || desc.bsg_arena_len > 0 {
            unsafe { raw_slice(desc.bsg_arena, desc.bsg_arena_len) }?.to_vec()
        } else if bsg_arena_path.is_none() && desc.bsg_descriptor.is_null() {
            return Err(invalid("missing BSG1 arena"));
        } else {
            Vec::new()
        };
        return pack_bsg1_sequence(&[(WILDCARD_FRAME, d_bytes, a_bytes)], denoise)
            .map_err(|e| invalid(&format!("{e:#}")));
    }

    if desc.bsg_frames.is_null() || desc.bsg_frame_count == 0 {
        return Err(invalid("bsg_frames and bsg_frame_count must both be set"));
    }
    let ptr = pointer(desc.bsg_frames.cast_mut())?;
    let items = unsafe { std::slice::from_raw_parts(ptr.as_ptr(), desc.bsg_frame_count) };
    let mut entries = Vec::with_capacity(items.len());
    for item in items {
        let dp = unsafe { opt_cstr(item.descriptor_path) }?;
        let ap = unsafe { opt_cstr(item.arena_path) }?;
        let d = if let Some(p) = dp {
            fs::read(p).map_err(io)?
        } else {
            if item.descriptor_len == 0 {
                return Err(invalid("empty per-frame BSG1 descriptor"));
            }
            unsafe { raw_slice(item.descriptor, item.descriptor_len) }?.to_vec()
        };
        let a = if let Some(p) = ap {
            fs::read(p).map_err(io)?
        } else {
            unsafe { raw_slice(item.arena, item.arena_len) }?.to_vec()
        };
        entries.push((item.frame, d, a));
    }
    pack_bsg1_sequence(&entries, denoise).map_err(|e| invalid(&format!("{e:#}")))
}

/// # Safety
/// See `include/baku.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_farm_submit_scene(
    farm: BaFarm,
    desc: *const BaFarmSceneDesc,
    out_job: *mut BaFarmJob,
) -> BaStatus {
    boundary(|| {
        let out = pointer(out_job)?;
        let d = unsafe { pointer(desc.cast_mut())?.read() };
        if d.width == 0 || d.height == 0 || d.samples == 0 {
            return Err(invalid("width, height and samples must be positive"));
        }
        let _ = device_from_abi(d.device)?;
        let _ = calibration_from_abi(d.calibration_mode)?;
        if d.cloud_only > 1 || d.force_cloud > 1 {
            return Err(invalid("cloud_only and force_cloud must be 0 or 1"));
        }
        if !matches!(
            d.output_format,
            BA_FARM_OUTPUT_PNG | BA_FARM_OUTPUT_EXR | BA_FARM_OUTPUT_RAW_RGBA8
        ) {
            return Err(invalid("unknown BaFarmOutputFormat"));
        }
        let output_dir = unsafe { opt_cstr(d.output_dir) }?;
        let frames = extract_frames(&d)?;
        let payload = unsafe { extract_scene_payload(&d) }?;

        let wire = WireSubmit {
            payload,
            frames,
            width: d.width,
            height: d.height,
            samples: d.samples,
            device: d.device,
            calibration_mode: d.calibration_mode,
            cloud_only: d.cloud_only != 0,
            force_cloud: d.force_cloud != 0,
            output_format: d.output_format,
            chunk_size: d.chunk_size,
            output_dir,
        };

        let node = get_farm(farm)?;
        let job_id = match &*node {
            FarmNode::Home(h) => h.backend.submit_prepared(wire).map_err(engine)?,
            FarmNode::Client(c) => c.submit(&wire).map_err(engine)?,
            FarmNode::Worker(_) => return Err(invalid("cannot submit jobs to a Worker handle")),
        };
        unsafe { out.write(job_id) };
        Ok(())
    })
}

/// # Safety
/// See `include/baku.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_farm_job_status(
    farm: BaFarm,
    job_id: BaFarmJob,
    out_status: *mut BaFarmJobStatus,
) -> BaStatus {
    boundary(|| {
        let out = pointer(out_status)?;
        if job_id == 0 {
            return Err(bad_handle());
        }
        let node = get_farm(farm)?;
        let status = match &*node {
            FarmNode::Home(h) => h
                .backend
                .wire_job_status(job_id)
                .map(|w| w.to_abi())
                .map_err(|_| bad_handle())?,
            FarmNode::Client(c) => c.job_status(job_id).map_err(|_| bad_handle())?,
            FarmNode::Worker(_) => return Err(invalid("Worker handle owns no jobs")),
        };
        unsafe { out.write(status) };
        Ok(())
    })
}

/// # Safety
/// See `include/baku.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_farm_job_wait(
    farm: BaFarm,
    job_id: BaFarmJob,
    timeout_ms: i64,
    on_frame: BaFarmFrameCallback,
    user_data: *mut c_void,
    out_status: *mut BaFarmJobStatus,
) -> BaStatus {
    boundary(|| {
        let out = pointer(out_status)?;
        if job_id == 0 {
            return Err(bad_handle());
        }
        let node = get_farm(farm)?;
        let (status, err_msg) = match &*node {
            FarmNode::Home(h) => h
                .backend
                .wait_job(job_id, timeout_ms, on_frame, user_data)
                .map_err(|_| bad_handle())?,
            FarmNode::Client(c) => c
                .job_wait(job_id, timeout_ms, on_frame, user_data)
                .map_err(engine)?,
            FarmNode::Worker(_) => return Err(invalid("Worker handle owns no jobs")),
        };
        unsafe { out.write(status) };
        if status.state == BA_FARM_JOB_FAILED {
            return Err(engine(
                err_msg.unwrap_or_else(|| "farm render job failed".into()),
            ));
        }
        Ok(())
    })
}

/// # Safety
/// See `include/baku.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_farm_job_cancel(farm: BaFarm, job_id: BaFarmJob) -> BaStatus {
    boundary(|| {
        if job_id == 0 {
            return Err(bad_handle());
        }
        let node = get_farm(farm)?;
        match &*node {
            FarmNode::Home(h) => h.backend.cancel_job(job_id).map_err(|_| bad_handle()),
            FarmNode::Client(c) => c.job_cancel(job_id).map_err(engine),
            FarmNode::Worker(_) => Err(invalid("Worker handle owns no jobs")),
        }
    })
}

/// # Safety
/// See `include/baku.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_farm_job_read_frame(
    farm: BaFarm,
    job_id: BaFarmJob,
    frame: i32,
    out_bytes: *mut BaBytes,
) -> BaStatus {
    boundary(|| {
        let out = pointer(out_bytes)?;
        if job_id == 0 {
            return Err(bad_handle());
        }
        let node = get_farm(farm)?;
        let bytes = match &*node {
            FarmNode::Home(h) => {
                let data = h
                    .backend
                    .read_job_frame(job_id, frame)
                    .map_err(|e| -> Failure { (BaStatus::Io, format!("{e:#}")) })?;
                BaBytes::from_vec(data)
            }
            FarmNode::Client(c) => c
                .job_read_frame(job_id, frame)
                .map_err(|e| -> Failure { (BaStatus::Io, format!("{e:#}")) })?,
            FarmNode::Worker(_) => return Err(invalid("Worker handle owns no jobs")),
        };
        unsafe { out.write(bytes) };
        Ok(())
    })
}

/* =========================================================================
 * 4. Raw BLAKE3 Content-Addressed Store (CAS) & Mesh Blob Staging
 * ========================================================================= */

/// # Safety
/// See `include/baku.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_farm_cas_put(
    farm: BaFarm,
    data: *const u8,
    len: usize,
    out_hash32: *mut BaHash32,
) -> BaStatus {
    boundary(|| {
        let out = pointer(out_hash32)?;
        let slice = unsafe { raw_slice(data, len) }?;
        let node = get_farm(farm)?;
        let digest = match &*node {
            FarmNode::Home(h) => block_on(h.backend.cas.put_raw(slice)).map_err(engine)?,
            FarmNode::Worker(w) => block_on(w.worker.store().put_raw(slice)).map_err(engine)?,
            FarmNode::Client(c) => c.cas_put(slice).map_err(engine)?,
        };
        unsafe { out.write(BaHash32 { bytes: digest }) };
        Ok(())
    })
}

/// # Safety
/// See `include/baku.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_farm_cas_has(
    farm: BaFarm,
    hash32: *const BaHash32,
    out_present: *mut u32,
) -> BaStatus {
    boundary(|| {
        let out = pointer(out_present)?;
        let hash = unsafe { pointer(hash32.cast_mut())?.read().bytes };
        let node = get_farm(farm)?;
        let present = match &*node {
            FarmNode::Home(h) => h.backend.cas_has(&hash).map_err(engine)?,
            FarmNode::Worker(w) => {
                let store = w.worker.store().clone();
                let ep = w.worker.endpoint();
                let peers: Vec<_> = w.worker.pinned_home_endpoint().into_iter().collect();
                block_on(async move {
                    if store.has_raw(&hash).await? {
                        return Ok::<_, anyhow::Error>(true);
                    }
                    if !peers.is_empty() && cas_mesh::remote_has(&ep, &peers, &hash).await {
                        return Ok(true);
                    }
                    Ok(false)
                })
                .map_err(engine)?
            }
            FarmNode::Client(c) => c.cas_has(&hash).map_err(engine)?,
        };
        unsafe { out.write(u32::from(present)) };
        Ok(())
    })
}

/// # Safety
/// See `include/baku.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_farm_cas_get(
    farm: BaFarm,
    hash32: *const BaHash32,
    out_bytes: *mut BaBytes,
) -> BaStatus {
    boundary(|| {
        let out = pointer(out_bytes)?;
        let hash = unsafe { pointer(hash32.cast_mut())?.read().bytes };
        let node = get_farm(farm)?;
        let bytes = match &*node {
            FarmNode::Home(h) => {
                let data = h
                    .backend
                    .cas_get(&hash)
                    .map_err(engine)?
                    .ok_or_else(|| (BaStatus::Io, "CAS blob not found".into()))?;
                BaBytes::from_vec(data)
            }
            FarmNode::Worker(w) => {
                let store = w.worker.store().clone();
                let ep = w.worker.endpoint();
                let peers: Vec<_> = w.worker.pinned_home_endpoint().into_iter().collect();
                let found = block_on(async move {
                    if let Some(b) = store.get_raw(&hash).await? {
                        return Ok::<_, anyhow::Error>(Some(b));
                    }
                    if !peers.is_empty() {
                        return cas_mesh::remote_get_and_promote(&store, &ep, &peers, &hash).await;
                    }
                    Ok(None)
                })
                .map_err(engine)?
                .ok_or_else(|| (BaStatus::Io, "CAS blob not found".into()))?;
                BaBytes::from_vec(found)
            }
            FarmNode::Client(c) => c
                .cas_get(&hash)
                .map_err(|e| -> Failure { (BaStatus::Io, format!("{e:#}")) })?,
        };
        unsafe { out.write(bytes) };
        Ok(())
    })
}

/* =========================================================================
 * 5. Raw Cloud Provider / Pod Control
 * ========================================================================= */

/// # Safety
/// See `include/baku.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_farm_cloud_list_pods(
    farm: BaFarm,
    provider: *const c_char,
    out_pods: *mut *mut BaFarmCloudPod,
    out_count: *mut usize,
) -> BaStatus {
    boundary(|| {
        let out_p = pointer(out_pods)?;
        let out_n = pointer(out_count)?;
        let prov = unsafe { opt_cstr(provider) }?;
        let node = get_farm(farm)?;
        let pods: Vec<BaFarmCloudPod> = match &*node {
            FarmNode::Home(h) => h
                .backend
                .cloud_list(prov.as_deref())
                .map_err(engine)?
                .into_iter()
                .map(PodRecord::into_abi)
                .collect(),
            FarmNode::Client(c) => c.cloud_list(prov.as_deref()).map_err(engine)?,
            FarmNode::Worker(_) => return Err(invalid("Worker handle cannot manage cloud pods")),
        };
        if pods.is_empty() {
            unsafe {
                out_p.write(ptr::null_mut());
                out_n.write(0);
            }
        } else {
            let mut boxed = pods.into_boxed_slice();
            let len = boxed.len();
            let ptr = boxed.as_mut_ptr();
            std::mem::forget(boxed);
            unsafe {
                out_p.write(ptr);
                out_n.write(len);
            }
        }
        Ok(())
    })
}

/// # Safety
/// See `include/baku.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_farm_cloud_pods_free(
    pods: *mut BaFarmCloudPod,
    count: usize,
) -> BaStatus {
    boundary(|| {
        if pods.is_null() {
            if count != 0 {
                return Err(invalid("NULL pods pointer with nonzero count"));
            }
            return Ok(());
        }
        pointer(pods)?;
        if count == 0 || count > (isize::MAX as usize) / size_of::<BaFarmCloudPod>() {
            return Err(invalid("invalid pods count"));
        }
        unsafe {
            let boxed = Box::from_raw(ptr::slice_from_raw_parts_mut(pods, count));
            for item in boxed.iter() {
                free_cstr(item.pod_id);
                free_cstr(item.provider);
                free_cstr(item.name);
                free_cstr(item.gpu_sku);
                free_cstr(item.region);
                free_cstr(item.network_volume_id);
                free_cstr(item.worker_image);
            }
        }
        Ok(())
    })
}

/// # Safety
/// See `include/baku.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_farm_cloud_scale(
    farm: BaFarm,
    scale_desc: *const BaFarmCloudScaleDesc,
) -> BaStatus {
    boundary(|| {
        let d = unsafe { pointer(scale_desc.cast_mut())?.read() };
        let provider = unsafe { req_cstr(d.provider, "cloud provider") }?;
        let gpu_sku = unsafe { req_cstr(d.gpu_sku, "gpu_sku") }?;
        let mut regions = Vec::new();
        if d.region_count > 0 {
            if d.regions.is_null() {
                return Err(invalid("regions pointer is NULL with nonzero region_count"));
            }
            let ptr = pointer(d.regions.cast_mut())?;
            let slice = unsafe { std::slice::from_raw_parts(ptr.as_ptr(), d.region_count) };
            for &r in slice {
                regions.push(unsafe { req_cstr(r, "region") }?);
            }
        }
        let req = ScaleRequest {
            provider,
            gpu_sku,
            count: d.count,
            gpus_per_pod: d.gpus_per_pod,
            regions,
            network_volume_id: unsafe { opt_cstr(d.network_volume_id) }?,
            volume_mount_path: unsafe { opt_cstr(d.volume_mount_path) }?,
            worker_image: unsafe { opt_cstr(d.worker_image) }?,
            disk_gb: d.disk_gb,
            max_lifetime_s: d.max_lifetime_s,
            budget_cap_micro_usd: d.budget_cap_micro_usd,
        };
        let node = get_farm(farm)?;
        match &*node {
            FarmNode::Home(h) => h.backend.cloud_scale(req).map_err(engine),
            FarmNode::Client(c) => c.cloud_scale(req).map_err(engine),
            FarmNode::Worker(_) => Err(invalid("Worker handle cannot scale cloud pods")),
        }
    })
}

/// # Safety
/// See `include/baku.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_farm_cloud_terminate(
    farm: BaFarm,
    provider: *const c_char,
    pod_id: *const c_char,
) -> BaStatus {
    boundary(|| {
        let prov = unsafe { opt_cstr(provider) }?;
        let pid = unsafe { opt_cstr(pod_id) }?;
        let node = get_farm(farm)?;
        match &*node {
            FarmNode::Home(h) => h
                .backend
                .cloud_terminate(prov.as_deref(), pid.as_deref())
                .map_err(engine),
            FarmNode::Client(c) => c
                .cloud_terminate(prov.as_deref(), pid.as_deref())
                .map_err(engine),
            FarmNode::Worker(_) => Err(invalid("Worker handle cannot terminate cloud pods")),
        }
    })
}
