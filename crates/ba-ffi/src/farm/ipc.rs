//! Local machine farm broker sockets (`watch.sock` + `control.sock` + `.cap`):
//! - `watch.sock` streams canonical `BKU1` `0xb0` (`FarmWatch` v2) frames,
//!   100% wire-compatible with `ba-daemon` and `ba_ui_rpc::binary::farm::Watch`.
//! - `control.sock` serves zero-JSON binary `BAFC` control RPCs for attached
//!   `ba_farm_connect` handles.
use crate::farm::{
    HomeBackend,
    cloud::{PodRecord, ScaleRequest},
    types::{
        BA_FARM_EVENT_ERROR, BA_FARM_EVENT_FRAME_VERIFIED, BA_FARM_EVENT_JOB_PROGRESS,
        BA_FARM_EVENT_PEER_JOINED, BA_FARM_EVENT_PEER_LEFT, BA_FARM_EVENT_PEER_STATE_CHANGED,
        BA_FARM_JOB_CANCELLED, BA_FARM_JOB_COMPLETED, BA_FARM_JOB_FAILED,
        BA_FARM_ROLE_BROKER_CLIENT, BA_FARM_ROLE_CLOUD_WORKER, BA_FARM_ROLE_HOME,
        BA_FARM_ROLE_LAN_WORKER, BaBytes, BaFarmCloudPod, BaFarmEndpointInfo, BaFarmFrameCallback,
        BaFarmFrameEvent, BaFarmJob, BaFarmJobStatus, BaFarmPeer, BaFarmWatchEvent, BaHash32,
        EventHub, WatchSubscriber, alloc_cstr, device_from_str, now_ms, peer_state_from_str,
    },
};
use anyhow::{Context, Result, anyhow, bail, ensure};
use ba_farm::{Hash, broker::telemetry::Encoder};
use ba_protocol::{
    platform::{self, OwnerOnly},
    transport::{self, Listener, MAX_ENDPOINT_PATH_BYTES, Stream},
};
use ba_ui_rpc::binary::{self, Call, Frame, Response};
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    ffi::c_void,
    fs,
    io::{BufReader, Read, Write},
    net::Shutdown,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

const BAFC_MAGIC: [u8; 4] = *b"BAFC";
const OP_PING: u8 = 1;
const OP_INFO: u8 = 2;
const OP_PEERS: u8 = 3;
const OP_ISSUE_INVITE: u8 = 4;
const OP_CAS_PUT: u8 = 5;
const OP_CAS_GET: u8 = 6;
const OP_CAS_HAS: u8 = 7;
const OP_SUBMIT: u8 = 8;
const OP_JOB_STATUS: u8 = 9;
const OP_JOB_CANCEL: u8 = 10;
const OP_JOB_READ_FRAME: u8 = 11;
const OP_JOB_EVENTS: u8 = 12;
const OP_CLOUD_LIST: u8 = 13;
const OP_CLOUD_SCALE: u8 = 14;
const OP_CLOUD_TERMINATE: u8 = 15;

#[derive(Serialize, Deserialize)]
pub(crate) struct WirePeer {
    pub peer_id: [u8; 32],
    pub abi_tag: [u8; 32],
    pub peer_id_hex: String,
    pub hostname: String,
    pub gpu_name: String,
    pub provider: String,
    pub role: u32,
    pub state: u32,
    pub device: u32,
    pub cpu_threads: u32,
    pub vram_mib: u64,
    pub rtt_ms: f64,
    pub active_leases: u32,
    pub cache_used_bytes: u64,
    pub cache_hit_bytes: u64,
}

impl WirePeer {
    pub(crate) fn into_abi(self) -> BaFarmPeer {
        BaFarmPeer {
            peer_id: BaHash32 {
                bytes: self.peer_id,
            },
            abi_tag: BaHash32 {
                bytes: self.abi_tag,
            },
            peer_id_hex: alloc_cstr(&self.peer_id_hex),
            hostname: alloc_cstr(&self.hostname),
            gpu_name: alloc_cstr(&self.gpu_name),
            provider: alloc_cstr(&self.provider),
            role: self.role,
            state: self.state,
            device: self.device,
            cpu_threads: self.cpu_threads,
            vram_mib: self.vram_mib,
            rtt_ms: self.rtt_ms,
            active_leases: self.active_leases,
            reserved: 0,
            cache_used_bytes: self.cache_used_bytes,
            cache_hit_bytes: self.cache_hit_bytes,
        }
    }
}

#[derive(Serialize, Deserialize)]
pub(crate) struct WireEndpointInfo {
    pub node_id: [u8; 32],
    pub node_id_hex: String,
    pub endpoint_addr: String,
    pub bound_port: u16,
    pub role: u16,
    pub flags: u32,
    pub runtime_dir: String,
    pub watch_sock_path: String,
    pub control_sock_path: String,
    pub cap_path: String,
    pub auth_token: [u8; 32],
    pub invite_ticket: String,
}

#[derive(Serialize, Deserialize)]
pub(crate) struct WireSubmit {
    pub payload: Vec<u8>,
    pub frames: Vec<i32>,
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    pub device: u32,
    pub calibration_mode: u32,
    pub cloud_only: bool,
    pub force_cloud: bool,
    pub output_format: u8,
    pub chunk_size: u32,
    pub output_dir: Option<String>,
}

#[derive(Serialize, Deserialize)]
pub(crate) struct WireJobStatus {
    pub state: u32,
    pub active_workers: u32,
    pub total_frames: u64,
    pub completed_frames: u64,
    pub verified_frames: u64,
    pub failed_frames: u64,
    pub in_flight_frames: u64,
    pub home_frames: u64,
    pub p2p_bytes: u64,
    pub elapsed_ms: u64,
    pub error: Option<String>,
}

impl WireJobStatus {
    pub(crate) fn to_abi(&self) -> BaFarmJobStatus {
        BaFarmJobStatus {
            state: self.state,
            active_workers: self.active_workers,
            total_frames: self.total_frames,
            completed_frames: self.completed_frames,
            verified_frames: self.verified_frames,
            failed_frames: self.failed_frames,
            in_flight_frames: self.in_flight_frames,
            home_frames: self.home_frames,
            p2p_bytes: self.p2p_bytes,
            elapsed_ms: self.elapsed_ms,
        }
    }
}

#[derive(Serialize, Deserialize)]
pub(crate) struct WireFrameEvent {
    pub job_id: u64,
    pub frame: i32,
    pub ordinal: u32,
    pub worker_id: [u8; 32],
    pub sha256: [u8; 32],
    pub byte_len: u64,
    pub elapsed_ms: u64,
    pub verified_frames: u64,
    pub total_frames: u64,
}

impl WireFrameEvent {
    pub(crate) fn to_abi(&self) -> BaFarmFrameEvent {
        BaFarmFrameEvent {
            job_id: self.job_id,
            frame: self.frame,
            ordinal: self.ordinal,
            worker_id: BaHash32 {
                bytes: self.worker_id,
            },
            sha256: BaHash32 { bytes: self.sha256 },
            byte_len: self.byte_len,
            elapsed_ms: self.elapsed_ms,
            verified_frames: self.verified_frames,
            total_frames: self.total_frames,
        }
    }
}

#[derive(Serialize, Deserialize)]
struct WireScale {
    provider: String,
    gpu_sku: String,
    count: u32,
    gpus_per_pod: u32,
    regions: Vec<String>,
    network_volume_id: Option<String>,
    volume_mount_path: Option<String>,
    worker_image: Option<String>,
    disk_gb: u32,
    max_lifetime_s: u32,
    budget_cap_micro_usd: u64,
}

fn write_owner_file(path: &Path, data: &[u8]) -> std::io::Result<()> {
    let mut opts = fs::OpenOptions::new();
    opts.write(true).create(true).truncate(true).owner_only();
    let mut f = opts.open(path)?;
    f.write_all(data)?;
    f.sync_all()
}

fn constant_time_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

fn write_bafc_req(s: &mut Stream, op: u8, payload: &[u8]) -> Result<()> {
    s.write_all(&BAFC_MAGIC)?;
    s.write_all(&[op])?;
    s.write_all(&(payload.len() as u64).to_le_bytes())?;
    if !payload.is_empty() {
        s.write_all(payload)?;
    }
    s.flush()?;
    Ok(())
}

fn read_bafc_req(s: &mut Stream) -> Result<(u8, Vec<u8>)> {
    let mut hdr = [0u8; 13];
    s.read_exact(&mut hdr)?;
    ensure!(hdr[..4] == BAFC_MAGIC, "invalid BAFC request magic");
    let op = hdr[4];
    let len = usize::try_from(u64::from_le_bytes(hdr[5..13].try_into().unwrap()))
        .context("BAFC payload exceeds memory")?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(len)
        .context("allocate BAFC request")?;
    buf.resize(len, 0);
    if len > 0 {
        s.read_exact(&mut buf)?;
    }
    Ok((op, buf))
}

fn write_bafc_resp(s: &mut Stream, ok: bool, payload: &[u8]) -> std::io::Result<()> {
    s.write_all(&[u8::from(ok)])?;
    s.write_all(&(payload.len() as u64).to_le_bytes())?;
    if !payload.is_empty() {
        s.write_all(payload)?;
    }
    s.flush()
}

fn read_bafc_resp(s: &mut Stream) -> Result<Vec<u8>> {
    let mut hdr = [0u8; 9];
    s.read_exact(&mut hdr)?;
    let ok = hdr[0] == 1;
    let len = usize::try_from(u64::from_le_bytes(hdr[1..9].try_into().unwrap()))
        .context("BAFC response exceeds memory")?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(len)
        .context("allocate BAFC response")?;
    buf.resize(len, 0);
    if len > 0 {
        s.read_exact(&mut buf)?;
    }
    if !ok {
        bail!("{}", String::from_utf8_lossy(&buf));
    }
    Ok(buf)
}

pub(crate) struct LocalBrokerServer {
    pub watch_sock: PathBuf,
    pub control_sock: PathBuf,
    pub cap_path: PathBuf,
    pub auth_token: [u8; 32],
    stopping: Arc<AtomicBool>,
    _short_dir: Option<tempfile::TempDir>,
    threads: Mutex<Vec<JoinHandle<()>>>,
}

impl LocalBrokerServer {
    pub(crate) fn bind(runtime_dir: &Path, backend: Arc<HomeBackend>) -> Result<Self> {
        fs::create_dir_all(runtime_dir)?;
        let candidate_ctrl = runtime_dir.join("control.sock");
        let (sock_dir, short_dir) = if candidate_ctrl.as_os_str().as_encoded_bytes().len()
            <= MAX_ENDPOINT_PATH_BYTES.saturating_sub(2)
        {
            (runtime_dir.to_path_buf(), None)
        } else {
            let short = tempfile::Builder::new()
                .prefix("baf-")
                .tempdir()
                .context("allocate short AF_UNIX directory")?;
            (short.path().to_path_buf(), Some(short))
        };

        let watch_sock = sock_dir.join("watch.sock");
        let control_sock = sock_dir.join("control.sock");
        let watch_cap = PathBuf::from(format!("{}.cap", watch_sock.display()));
        let control_cap = PathBuf::from(format!("{}.cap", control_sock.display()));
        let _ = transport::remove_endpoint(&watch_sock);
        let _ = transport::remove_endpoint(&control_sock);

        let auth_token: Hash = ba_farm::random();
        let watch_listener = transport::bind(&watch_sock)
            .with_context(|| format!("bind watch.sock at {}", watch_sock.display()))?;
        let control_listener = transport::bind(&control_sock)
            .with_context(|| format!("bind control.sock at {}", control_sock.display()))?;
        write_owner_file(&watch_cap, &auth_token)?;
        write_owner_file(&control_cap, &auth_token)?;

        // Also write capability + endpoints pointer in runtime_dir when using a short socket dir.
        let primary_cap = runtime_dir.join("watch.sock.cap");
        if primary_cap != watch_cap {
            write_owner_file(&primary_cap, &auth_token)?;
            write_owner_file(&runtime_dir.join("control.sock.cap"), &auth_token)?;
        }
        let pointer_text = format!(
            "{}\n{}\n{}\n",
            watch_sock.display(),
            control_sock.display(),
            watch_cap.display()
        );
        write_owner_file(&runtime_dir.join("farm.endpoints"), pointer_text.as_bytes())?;

        let stopping = Arc::new(AtomicBool::new(false));
        let stop_w = stopping.clone();
        let backend_w = backend.clone();
        let watch_thread = thread::spawn(move || {
            serve_watch_listener(watch_listener, auth_token, backend_w, stop_w);
        });

        let stop_c = stopping.clone();
        let backend_c = backend;
        let control_thread = thread::spawn(move || {
            serve_control_listener(control_listener, auth_token, backend_c, stop_c);
        });

        Ok(Self {
            watch_sock,
            control_sock,
            cap_path: watch_cap,
            auth_token,
            stopping,
            _short_dir: short_dir,
            threads: Mutex::new(vec![watch_thread, control_thread]),
        })
    }

    pub(crate) fn shutdown(&self) {
        if !self.stopping.swap(true, Ordering::SeqCst) {
            let _ = transport::connect(&self.watch_sock);
            let _ = transport::connect(&self.control_sock);
            let mut handles = self.threads.lock().unwrap_or_else(|e| e.into_inner());
            for h in handles.drain(..) {
                let _ = h.join();
            }
            let _ = transport::remove_endpoint(&self.watch_sock);
            let _ = transport::remove_endpoint(&self.control_sock);
            let _ = fs::remove_file(format!("{}.cap", self.watch_sock.display()));
            let _ = fs::remove_file(format!("{}.cap", self.control_sock.display()));
        }
    }
}

impl Drop for LocalBrokerServer {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn verify_stream_cap(s: &mut Stream, expected: &[u8; 32]) -> Result<()> {
    s.set_read_timeout(Some(Duration::from_secs(5)))?;
    s.set_write_timeout(Some(Duration::from_secs(10)))?;
    let mut given = [0u8; 32];
    s.read_exact(&mut given)?;
    ensure!(
        constant_time_eq_32(&given, expected),
        "invalid broker capability"
    );
    Ok(())
}

fn serve_watch_listener(
    listener: Listener,
    cap: [u8; 32],
    backend: Arc<HomeBackend>,
    stopping: Arc<AtomicBool>,
) {
    while !stopping.load(Ordering::SeqCst) {
        let Ok((mut stream, _)) = listener.accept() else {
            if stopping.load(Ordering::SeqCst) {
                break;
            }
            continue;
        };
        if stopping.load(Ordering::SeqCst) {
            break;
        }
        let backend = backend.clone();
        let stopping = stopping.clone();
        thread::spawn(move || {
            if verify_stream_cap(&mut stream, &cap).is_err() {
                return;
            }
            let mut magic = [0u8; 4];
            if stream.read_exact(&mut magic).is_err() || magic != binary::MAGIC {
                return;
            }
            let Ok(req) = binary::Request::read(&mut stream, 4096) else {
                return;
            };
            if !matches!(req.call, Call::FarmWatch {}) {
                return;
            }
            let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
            let mut encoder = Encoder::default();
            while !stopping.load(Ordering::SeqCst) {
                let snap = backend.home.telemetry();
                let Some(payload) = encoder.encode(&snap) else {
                    break;
                };
                let Ok(prefix) = (Response::FarmWatch {}).prefix(req.id, payload.len()) else {
                    break;
                };
                if stream.write_all(&prefix).is_err()
                    || stream.write_all(&payload).is_err()
                    || stream.flush().is_err()
                {
                    break;
                }
                let stop_check = stopping.clone();
                let home = backend.home.clone();
                super::block_on(async move {
                    let notified = home.telemetry_changed();
                    let _ = tokio::time::timeout(Duration::from_millis(250), notified).await;
                    if !stop_check.load(Ordering::SeqCst) {
                        tokio::time::sleep(Duration::from_millis(25)).await;
                    }
                });
            }
        });
    }
}

fn serve_control_listener(
    listener: Listener,
    cap: [u8; 32],
    backend: Arc<HomeBackend>,
    stopping: Arc<AtomicBool>,
) {
    while !stopping.load(Ordering::SeqCst) {
        let Ok((mut stream, _)) = listener.accept() else {
            if stopping.load(Ordering::SeqCst) {
                break;
            }
            continue;
        };
        if stopping.load(Ordering::SeqCst) {
            break;
        }
        let backend = backend.clone();
        thread::spawn(move || {
            if verify_stream_cap(&mut stream, &cap).is_err() {
                return;
            }
            let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
            let _ = stream.set_write_timeout(Some(Duration::from_secs(60)));
            while let Ok((op, body)) = read_bafc_req(&mut stream) {
                let reply: Result<Vec<u8>> = handle_bafc_op(&backend, op, &body);
                let sent = match reply {
                    Ok(bytes) => write_bafc_resp(&mut stream, true, &bytes),
                    Err(err) => write_bafc_resp(&mut stream, false, format!("{err:#}").as_bytes()),
                };
                if sent.is_err() {
                    break;
                }
            }
        });
    }
}

fn handle_bafc_op(backend: &Arc<HomeBackend>, op: u8, body: &[u8]) -> Result<Vec<u8>> {
    match op {
        OP_PING => Ok(vec![1]),
        OP_INFO => Ok(serde_json::to_vec(&backend.wire_endpoint_info()?)?),
        OP_PEERS => Ok(serde_json::to_vec(&backend.collect_wire_peers())?),
        OP_ISSUE_INVITE => {
            ensure!(body.len() == 41, "invalid OP_ISSUE_INVITE length");
            let worker_id = if body[0] == 1 {
                let mut arr = [0u8; 32];
                arr.copy_from_slice(&body[1..33]);
                Some(arr)
            } else {
                None
            };
            let lifetime_s = u64::from_le_bytes(body[33..41].try_into().unwrap());
            let ticket = backend.issue_invite_bytes(worker_id, lifetime_s)?;
            Ok(ticket)
        }
        OP_CAS_PUT => {
            let hash = super::block_on(backend.cas.put_raw(body))?;
            Ok(hash.to_vec())
        }
        OP_CAS_GET => {
            let hash: [u8; 32] = body
                .try_into()
                .map_err(|_| anyhow!("expected 32-byte hash"))?;
            backend
                .cas_get(&hash)?
                .ok_or_else(|| anyhow!("CAS blob not found"))
        }
        OP_CAS_HAS => {
            let hash: [u8; 32] = body
                .try_into()
                .map_err(|_| anyhow!("expected 32-byte hash"))?;
            let present = backend.cas_has(&hash)?;
            Ok(vec![u8::from(present)])
        }
        OP_SUBMIT => {
            let req: WireSubmit = serde_json::from_slice(body)?;
            let job_id = backend.submit_prepared(req)?;
            Ok(job_id.to_le_bytes().to_vec())
        }
        OP_JOB_STATUS => {
            let raw: [u8; 8] = body
                .try_into()
                .map_err(|_| anyhow!("expected 8-byte job_id"))?;
            let job_id = u64::from_le_bytes(raw);
            let status = backend.wire_job_status(job_id)?;
            Ok(serde_json::to_vec(&status)?)
        }
        OP_JOB_CANCEL => {
            let raw: [u8; 8] = body
                .try_into()
                .map_err(|_| anyhow!("expected 8-byte job_id"))?;
            let job_id = u64::from_le_bytes(raw);
            backend.cancel_job(job_id)?;
            Ok(Vec::new())
        }
        OP_JOB_READ_FRAME => {
            ensure!(body.len() == 12, "invalid OP_JOB_READ_FRAME length");
            let job_id = u64::from_le_bytes(body[..8].try_into().unwrap());
            let frame = i32::from_le_bytes(body[8..12].try_into().unwrap());
            backend.read_job_frame(job_id, frame)
        }
        OP_JOB_EVENTS => {
            ensure!(body.len() == 16, "invalid OP_JOB_EVENTS length");
            let job_id = u64::from_le_bytes(body[..8].try_into().unwrap());
            let cursor = usize::try_from(u64::from_le_bytes(body[8..16].try_into().unwrap()))?;
            let (status, events) = backend.job_events_since(job_id, cursor)?;
            Ok(serde_json::to_vec(&(status, events))?)
        }
        OP_CLOUD_LIST => {
            let filter = if body.is_empty() {
                None
            } else {
                Some(std::str::from_utf8(body)?)
            };
            let pods = backend.cloud_list(filter)?;
            Ok(serde_json::to_vec(&pods)?)
        }
        OP_CLOUD_SCALE => {
            let ws: WireScale = serde_json::from_slice(body)?;
            backend.cloud_scale(ScaleRequest {
                provider: ws.provider,
                gpu_sku: ws.gpu_sku,
                count: ws.count,
                gpus_per_pod: ws.gpus_per_pod,
                regions: ws.regions,
                network_volume_id: ws.network_volume_id,
                volume_mount_path: ws.volume_mount_path,
                worker_image: ws.worker_image,
                disk_gb: ws.disk_gb,
                max_lifetime_s: ws.max_lifetime_s,
                budget_cap_micro_usd: ws.budget_cap_micro_usd,
            })?;
            Ok(Vec::new())
        }
        OP_CLOUD_TERMINATE => {
            let args: (Option<String>, Option<String>) = serde_json::from_slice(body)?;
            backend.cloud_terminate(args.0.as_deref(), args.1.as_deref())?;
            Ok(Vec::new())
        }
        _ => bail!("unknown BAFC control opcode {op}"),
    }
}

/// Client attached to an existing local machine farm broker via `ba_farm_connect`.
pub(crate) struct BrokerClient {
    pub runtime_dir: PathBuf,
    pub watch_sock: PathBuf,
    pub control_sock: PathBuf,
    pub cap_path: PathBuf,
    pub watch_cap: [u8; 32],
    pub control_cap: Option<[u8; 32]>,
    pub has_bafc: bool,
    pub hub: Arc<EventHub>,
    stopping: Arc<AtomicBool>,
    watch_pump: Mutex<Option<(Arc<Stream>, JoinHandle<()>)>>,
}

impl BrokerClient {
    pub(crate) fn connect(
        runtime_dir_opt: Option<String>,
        cap_path_opt: Option<String>,
    ) -> Result<Self> {
        let base_dir = runtime_dir_opt
            .map(PathBuf::from)
            .unwrap_or_else(platform::runtime_dir);
        let (watch_sock, control_sock, default_cap) = resolve_broker_paths(&base_dir)?;
        let chosen_cap_path = cap_path_opt.map(PathBuf::from).unwrap_or(default_cap);
        let cap_bytes = fs::read(&chosen_cap_path)
            .with_context(|| format!("read capability file {}", chosen_cap_path.display()))?;
        ensure!(
            cap_bytes.len() == 32,
            "broker capability file must be exactly 32 bytes"
        );
        let mut watch_cap = [0u8; 32];
        watch_cap.copy_from_slice(&cap_bytes);

        let ctrl_cap_file = PathBuf::from(format!("{}.cap", control_sock.display()));
        let control_cap = if ctrl_cap_file.is_file() {
            fs::read(&ctrl_cap_file)
                .ok()
                .and_then(|b| <[u8; 32]>::try_from(b.as_slice()).ok())
        } else {
            Some(watch_cap)
        };

        // Probe BAFC control channel first; fall back to BKU1 watch.sock probe.
        let mut has_bafc = false;
        if let Some(ccap) = control_cap
            && let Ok(mut cs) = transport::connect(&control_sock)
        {
            let _ = cs.set_read_timeout(Some(Duration::from_secs(3)));
            let _ = cs.set_write_timeout(Some(Duration::from_secs(3)));
            if cs.write_all(&ccap).is_ok()
                && write_bafc_req(&mut cs, OP_PING, &[]).is_ok()
                && read_bafc_resp(&mut cs).is_ok_and(|r| r == [1])
            {
                has_bafc = true;
            }
        }

        if !has_bafc {
            // Verify real BKU1 FarmWatch handshake against watch.sock!
            let _ = read_one_watch_snapshot(&watch_sock, &watch_cap)?;
        }

        Ok(Self {
            runtime_dir: base_dir,
            watch_sock,
            control_sock,
            cap_path: chosen_cap_path,
            watch_cap,
            control_cap,
            has_bafc,
            hub: Arc::new(EventHub::default()),
            stopping: Arc::new(AtomicBool::new(false)),
            watch_pump: Mutex::new(None),
        })
    }

    fn bafc_call(&self, op: u8, payload: &[u8]) -> Result<Vec<u8>> {
        ensure!(
            self.has_bafc,
            "attached broker watch socket is read-only; control endpoint does not expose BAFC"
        );
        let cap = self.control_cap.unwrap_or(self.watch_cap);
        let mut s = transport::connect(&self.control_sock)
            .with_context(|| format!("connect control.sock {}", self.control_sock.display()))?;
        s.set_read_timeout(Some(Duration::from_secs(60)))?;
        s.set_write_timeout(Some(Duration::from_secs(60)))?;
        s.write_all(&cap)?;
        write_bafc_req(&mut s, op, payload)?;
        read_bafc_resp(&mut s)
    }

    pub(crate) fn endpoint_info(&self) -> Result<BaFarmEndpointInfo> {
        if self.has_bafc {
            let raw = self.bafc_call(OP_INFO, &[])?;
            let info: WireEndpointInfo = serde_json::from_slice(&raw)?;
            return Ok(BaFarmEndpointInfo {
                node_id: BaHash32 {
                    bytes: info.node_id,
                },
                node_id_hex: alloc_cstr(&info.node_id_hex),
                endpoint_addr: alloc_cstr(&info.endpoint_addr),
                bound_port: info.bound_port,
                role: BA_FARM_ROLE_BROKER_CLIENT as u16,
                flags: info.flags,
                runtime_dir: alloc_cstr(&self.runtime_dir.to_string_lossy()),
                watch_sock_path: alloc_cstr(&self.watch_sock.to_string_lossy()),
                control_sock_path: alloc_cstr(&self.control_sock.to_string_lossy()),
                cap_path: alloc_cstr(&self.cap_path.to_string_lossy()),
                auth_token: self.watch_cap,
                invite_ticket: alloc_cstr(&info.invite_ticket),
            });
        }
        let snap = read_one_watch_snapshot(&self.watch_sock, &self.watch_cap)?;
        let mut node_id = [0u8; 32];
        let mut node_hex = String::new();
        if let Some(home_node) = snap.nodes.first() {
            node_hex = home_node.id.clone();
            let _ = hex::decode_to_slice(&node_hex, &mut node_id);
        }
        Ok(BaFarmEndpointInfo {
            node_id: BaHash32 { bytes: node_id },
            node_id_hex: alloc_cstr(&node_hex),
            endpoint_addr: alloc_cstr(""),
            bound_port: 0,
            role: BA_FARM_ROLE_BROKER_CLIENT as u16,
            flags: 1,
            runtime_dir: alloc_cstr(&self.runtime_dir.to_string_lossy()),
            watch_sock_path: alloc_cstr(&self.watch_sock.to_string_lossy()),
            control_sock_path: alloc_cstr(&self.control_sock.to_string_lossy()),
            cap_path: alloc_cstr(&self.cap_path.to_string_lossy()),
            auth_token: self.watch_cap,
            invite_ticket: alloc_cstr(""),
        })
    }

    pub(crate) fn peers(&self) -> Result<Vec<BaFarmPeer>> {
        if self.has_bafc {
            let raw = self.bafc_call(OP_PEERS, &[])?;
            let list: Vec<WirePeer> = serde_json::from_slice(&raw)?;
            return Ok(list.into_iter().map(WirePeer::into_abi).collect());
        }
        let snap = read_one_watch_snapshot(&self.watch_sock, &self.watch_cap)?;
        let mut out = Vec::with_capacity(snap.nodes.len());
        for n in snap.nodes {
            let mut id_bytes = [0u8; 32];
            let _ = hex::decode_to_slice(&n.id, &mut id_bytes);
            let role = match n.role.as_str() {
                "home" => BA_FARM_ROLE_HOME,
                "cloud" => BA_FARM_ROLE_CLOUD_WORKER,
                _ => BA_FARM_ROLE_LAN_WORKER,
            };
            let quarantined = !n.last_error.is_empty() || n.health_status == "unhealthy";
            out.push(BaFarmPeer {
                peer_id: BaHash32 { bytes: id_bytes },
                abi_tag: BaHash32 { bytes: [0; 32] },
                peer_id_hex: alloc_cstr(&n.id),
                hostname: alloc_cstr(&n.label),
                gpu_name: alloc_cstr(if n.preset.is_empty() {
                    &n.cycles
                } else {
                    &n.preset
                }),
                provider: alloc_cstr(&n.provider),
                role,
                state: peer_state_from_str(&n.state, quarantined),
                device: device_from_str(&n.cycles),
                cpu_threads: 0,
                vram_mib: 0,
                rtt_ms: (n.rtt_us as f64) / 1000.0,
                active_leases: n.leased_frames.len() as u32,
                reserved: 0,
                cache_used_bytes: n.cache_used_bytes,
                cache_hit_bytes: n.cache_hit_bytes,
            });
        }
        Ok(out)
    }

    pub(crate) fn open_watch(&self) -> Result<Arc<WatchSubscriber>> {
        let sub = self.hub.subscribe().map_err(|(_, msg)| anyhow!("{msg}"))?;
        let mut guard = self.watch_pump.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            let mut stream = transport::connect(&self.watch_sock)?;
            stream.set_read_timeout(Some(Duration::from_secs(5)))?;
            stream.set_write_timeout(Some(Duration::from_secs(5)))?;
            stream.write_all(&self.watch_cap)?;
            let req = (Call::FarmWatch {}).request(1, None, None)?;
            stream.write_all(&req)?;
            stream.flush()?;
            stream.set_read_timeout(None)?;
            let shared_stream = Arc::new(stream);
            let reader_stream = shared_stream.clone();
            let hub = self.hub.clone();
            let stopping = self.stopping.clone();
            let handle = thread::spawn(move || {
                pump_bku1_watch(reader_stream, hub, stopping);
            });
            *guard = Some((shared_stream, handle));
        }
        Ok(sub)
    }

    pub(crate) fn issue_invite(
        &self,
        worker_id: Option<[u8; 32]>,
        lifetime_s: u64,
    ) -> Result<Vec<u8>> {
        let mut req = [0u8; 41];
        if let Some(id) = worker_id {
            req[0] = 1;
            req[1..33].copy_from_slice(&id);
        }
        req[33..41].copy_from_slice(&lifetime_s.to_le_bytes());
        self.bafc_call(OP_ISSUE_INVITE, &req)
    }

    pub(crate) fn cas_put(&self, data: &[u8]) -> Result<[u8; 32]> {
        let resp = self.bafc_call(OP_CAS_PUT, data)?;
        resp.as_slice()
            .try_into()
            .map_err(|_| anyhow!("invalid CAS hash reply"))
    }

    pub(crate) fn cas_get(&self, hash: &[u8; 32]) -> Result<BaBytes> {
        let resp = self.bafc_call(OP_CAS_GET, hash)?;
        Ok(BaBytes::from_vec(resp))
    }

    pub(crate) fn cas_has(&self, hash: &[u8; 32]) -> Result<bool> {
        let resp = self.bafc_call(OP_CAS_HAS, hash)?;
        Ok(resp.first().copied() == Some(1))
    }

    pub(crate) fn submit(&self, req: &WireSubmit) -> Result<BaFarmJob> {
        let resp = self.bafc_call(OP_SUBMIT, &serde_json::to_vec(req)?)?;
        let arr: [u8; 8] = resp
            .as_slice()
            .try_into()
            .map_err(|_| anyhow!("invalid job_id reply"))?;
        Ok(u64::from_le_bytes(arr))
    }

    pub(crate) fn job_status(&self, job_id: BaFarmJob) -> Result<BaFarmJobStatus> {
        let resp = self.bafc_call(OP_JOB_STATUS, &job_id.to_le_bytes())?;
        let st: WireJobStatus = serde_json::from_slice(&resp)?;
        Ok(st.to_abi())
    }

    pub(crate) fn job_wait(
        &self,
        job_id: BaFarmJob,
        timeout_ms: i64,
        on_frame: BaFarmFrameCallback,
        user_data: *mut c_void,
    ) -> Result<(BaFarmJobStatus, Option<String>)> {
        let start = Instant::now();
        let mut cursor = 0usize;
        loop {
            let mut req = [0u8; 16];
            req[..8].copy_from_slice(&job_id.to_le_bytes());
            req[8..16].copy_from_slice(&(cursor as u64).to_le_bytes());
            let resp = self.bafc_call(OP_JOB_EVENTS, &req)?;
            let (st, events): (WireJobStatus, Vec<WireFrameEvent>) = serde_json::from_slice(&resp)?;
            if let Some(cb) = on_frame {
                for ev in &events {
                    let abi_ev = ev.to_abi();
                    unsafe { cb(&raw const abi_ev, user_data) };
                }
            }
            cursor += events.len();
            if matches!(
                st.state,
                BA_FARM_JOB_COMPLETED | BA_FARM_JOB_CANCELLED | BA_FARM_JOB_FAILED
            ) {
                return Ok((st.to_abi(), st.error));
            }
            if timeout_ms == 0
                || (timeout_ms > 0 && start.elapsed() >= Duration::from_millis(timeout_ms as u64))
            {
                return Ok((st.to_abi(), None));
            }
            thread::sleep(Duration::from_millis(15));
        }
    }

    pub(crate) fn job_cancel(&self, job_id: BaFarmJob) -> Result<()> {
        let _ = self.bafc_call(OP_JOB_CANCEL, &job_id.to_le_bytes())?;
        Ok(())
    }

    pub(crate) fn job_read_frame(&self, job_id: BaFarmJob, frame: i32) -> Result<BaBytes> {
        let mut req = [0u8; 12];
        req[..8].copy_from_slice(&job_id.to_le_bytes());
        req[8..12].copy_from_slice(&frame.to_le_bytes());
        let resp = self.bafc_call(OP_JOB_READ_FRAME, &req)?;
        Ok(BaBytes::from_vec(resp))
    }

    pub(crate) fn cloud_list(&self, provider: Option<&str>) -> Result<Vec<BaFarmCloudPod>> {
        let payload = provider.unwrap_or("").as_bytes();
        let resp = self.bafc_call(OP_CLOUD_LIST, payload)?;
        let list: Vec<PodRecord> = serde_json::from_slice(&resp)?;
        Ok(list.into_iter().map(PodRecord::into_abi).collect())
    }

    pub(crate) fn cloud_scale(&self, req: ScaleRequest) -> Result<()> {
        let ws = WireScale {
            provider: req.provider,
            gpu_sku: req.gpu_sku,
            count: req.count,
            gpus_per_pod: req.gpus_per_pod,
            regions: req.regions,
            network_volume_id: req.network_volume_id,
            volume_mount_path: req.volume_mount_path,
            worker_image: req.worker_image,
            disk_gb: req.disk_gb,
            max_lifetime_s: req.max_lifetime_s,
            budget_cap_micro_usd: req.budget_cap_micro_usd,
        };
        let _ = self.bafc_call(OP_CLOUD_SCALE, &serde_json::to_vec(&ws)?)?;
        Ok(())
    }

    pub(crate) fn cloud_terminate(
        &self,
        provider: Option<&str>,
        pod_id: Option<&str>,
    ) -> Result<()> {
        let body = serde_json::to_vec(&(provider.map(str::to_owned), pod_id.map(str::to_owned)))?;
        let _ = self.bafc_call(OP_CLOUD_TERMINATE, &body)?;
        Ok(())
    }

    pub(crate) fn shutdown(&self) {
        if !self.stopping.swap(true, Ordering::SeqCst) {
            self.hub.close_all();
            if let Some((stream, handle)) = self
                .watch_pump
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
            {
                transport::interrupt(&stream, Shutdown::Both);
                let _ = handle.join();
            }
        }
    }
}

impl Drop for BrokerClient {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn resolve_broker_paths(base: &Path) -> Result<(PathBuf, PathBuf, PathBuf)> {
    for dir in [base.to_path_buf(), base.join("farm")] {
        let endpoints_file = dir.join("farm.endpoints");
        if let Ok(text) = fs::read_to_string(&endpoints_file) {
            let mut lines = text.lines();
            if let (Some(w), Some(c), Some(cap)) = (lines.next(), lines.next(), lines.next()) {
                return Ok((PathBuf::from(w), PathBuf::from(c), PathBuf::from(cap)));
            }
        }
        let w = dir.join("watch.sock");
        let c = dir.join("control.sock");
        let cap = dir.join("watch.sock.cap");
        if w.exists() || cap.exists() {
            return Ok((w, c, cap));
        }
    }
    let farm_dir = if base.ends_with("farm") {
        base.to_path_buf()
    } else {
        base.join("farm")
    };
    Ok((
        farm_dir.join("watch.sock"),
        farm_dir.join("control.sock"),
        farm_dir.join("watch.sock.cap"),
    ))
}

fn read_one_watch_snapshot(watch_sock: &Path, cap: &[u8; 32]) -> Result<binary::farm::Snapshot> {
    let mut stream = transport::connect(watch_sock)
        .with_context(|| format!("connect watch.sock {}", watch_sock.display()))?;
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;
    stream.set_write_timeout(Some(Duration::from_secs(5)))?;
    stream.write_all(cap)?;
    let req = (Call::FarmWatch {}).request(1, None, None)?;
    stream.write_all(&req)?;
    stream.flush()?;
    let mut reader = BufReader::new(stream);
    let mut watch = binary::farm::Watch::new();
    loop {
        let frame = Frame::read(&mut reader, 1)?;
        match frame.response {
            Response::FarmWatch {} => {
                watch.apply(&frame.buffers[0])?;
                return Ok(watch.into_snapshot());
            }
            Response::Heartbeat {} => continue,
            Response::Error { message, .. } => bail!("broker watch error: {message}"),
            _ => bail!("unexpected broker watch response"),
        }
    }
}

fn pump_bku1_watch(stream: Arc<Stream>, hub: Arc<EventHub>, stopping: Arc<AtomicBool>) {
    let mut reader = BufReader::new(&*stream);
    let mut watch = binary::farm::Watch::new();
    let mut prev_peers: HashMap<[u8; 32], u32> = HashMap::new();
    let mut prev_verified: HashMap<String, u32> = HashMap::new();
    while !stopping.load(Ordering::SeqCst) {
        let Ok(frame) = Frame::read(&mut reader, 1) else {
            break;
        };
        match frame.response {
            Response::FarmWatch {} => {
                let Ok(snap) = watch.apply(&frame.buffers[0]) else {
                    break;
                };
                let mut current_peers = HashMap::new();
                for n in &snap.nodes {
                    if n.role == "home" {
                        continue;
                    }
                    let mut id = [0u8; 32];
                    let _ = hex::decode_to_slice(&n.id, &mut id);
                    let quarantined = !n.last_error.is_empty() || n.health_status == "unhealthy";
                    let st = peer_state_from_str(&n.state, quarantined);
                    current_peers.insert(id, st);
                    match prev_peers.get(&id) {
                        None => hub.emit(BaFarmWatchEvent {
                            kind: BA_FARM_EVENT_PEER_JOINED,
                            peer_state: st,
                            peer_id: BaHash32 { bytes: id },
                            timestamp_ms: now_ms(),
                            ..Default::default()
                        }),
                        Some(&old) if old != st => {
                            let kind = if st == crate::farm::types::BA_FARM_PEER_OFFLINE {
                                BA_FARM_EVENT_PEER_LEFT
                            } else if old == crate::farm::types::BA_FARM_PEER_OFFLINE {
                                BA_FARM_EVENT_PEER_JOINED
                            } else {
                                BA_FARM_EVENT_PEER_STATE_CHANGED
                            };
                            hub.emit(BaFarmWatchEvent {
                                kind,
                                peer_state: st,
                                peer_id: BaHash32 { bytes: id },
                                timestamp_ms: now_ms(),
                                ..Default::default()
                            });
                        }
                        _ => {}
                    }
                }
                for &old_id in prev_peers.keys() {
                    if !current_peers.contains_key(&old_id) {
                        hub.emit(BaFarmWatchEvent {
                            kind: BA_FARM_EVENT_PEER_LEFT,
                            peer_id: BaHash32 { bytes: old_id },
                            timestamp_ms: now_ms(),
                            ..Default::default()
                        });
                    }
                }
                prev_peers = current_peers;

                for j in &snap.jobs {
                    let prev = prev_verified
                        .insert(j.session.clone(), j.verified)
                        .unwrap_or(0);
                    if j.verified > prev {
                        hub.emit(BaFarmWatchEvent {
                            kind: BA_FARM_EVENT_FRAME_VERIFIED,
                            completed_frames: j.verified,
                            total_frames: j.total,
                            elapsed_ms: j.elapsed_s * 1000,
                            timestamp_ms: now_ms(),
                            ..Default::default()
                        });
                    }
                    hub.emit(BaFarmWatchEvent {
                        kind: BA_FARM_EVENT_JOB_PROGRESS,
                        completed_frames: j.verified,
                        total_frames: j.total,
                        elapsed_ms: j.elapsed_s * 1000,
                        payload_bytes: j.output_bytes,
                        timestamp_ms: now_ms(),
                        ..Default::default()
                    });
                }
            }
            Response::Heartbeat {} => {}
            Response::Error { .. } => {
                hub.emit(BaFarmWatchEvent {
                    kind: BA_FARM_EVENT_ERROR,
                    error_code: 1,
                    timestamp_ms: now_ms(),
                    ..Default::default()
                });
                break;
            }
            _ => break,
        }
    }
    hub.close_all();
}
