//! Raw C ABI structs, enum constants, owned `BaBytes` memory management, and
//! kernel-waitable watch subscribers matching `include/baku.h`.
use crate::{BaStatus, Result, boundary, invalid, io, pointer};
use ba_protocol::transport;
use std::{
    collections::VecDeque,
    ffi::{CStr, CString, c_char, c_void},
    io::{Read, Write},
    ptr,
    sync::{Arc, Condvar, Mutex, Weak},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

pub type BaFarm = u64;
pub type BaFarmWorker = u64;
pub type BaFarmWatch = u64;
pub type BaFarmJob = u64;

pub const BA_FARM_ROLE_HOME: u32 = 0;
pub const BA_FARM_ROLE_LAN_WORKER: u32 = 1;
pub const BA_FARM_ROLE_CLOUD_WORKER: u32 = 2;
pub const BA_FARM_ROLE_BROKER_CLIENT: u32 = 3;

pub const BA_FARM_PEER_IDLE: u32 = 0;
pub const BA_FARM_PEER_BUSY: u32 = 1;
pub const BA_FARM_PEER_OFFLINE: u32 = 2;
pub const BA_FARM_PEER_QUARANTINED: u32 = 3;
pub const BA_FARM_PEER_WARMING: u32 = 4;
pub const BA_FARM_PEER_RECONNECTING: u32 = 5;
pub const BA_FARM_PEER_DRAINING: u32 = 6;

pub const BA_FARM_DEVICE_CPU: u32 = 0;
pub const BA_FARM_DEVICE_OPTIX: u32 = 1;
pub const BA_FARM_DEVICE_CUDA: u32 = 2;
pub const BA_FARM_DEVICE_HIP: u32 = 3;
pub const BA_FARM_DEVICE_ONEAPI: u32 = 4;
pub const BA_FARM_DEVICE_METAL: u32 = 5;
pub const BA_FARM_DEVICE_AUTO: u32 = 6;

pub const BA_FARM_CALIBRATION_DEFAULT: u32 = 0;
pub const BA_FARM_CALIBRATION_STRICT: u32 = 1;
pub const BA_FARM_CALIBRATION_OFF: u32 = 2;

pub const BA_FARM_OUTPUT_PNG: u8 = 0;
pub const BA_FARM_OUTPUT_EXR: u8 = 1;
pub const BA_FARM_OUTPUT_RAW_RGBA8: u8 = 2;

pub const BA_FARM_JOB_QUEUED: u32 = 0;
pub const BA_FARM_JOB_RUNNING: u32 = 1;
pub const BA_FARM_JOB_COMPLETED: u32 = 2;
pub const BA_FARM_JOB_CANCELLED: u32 = 3;
pub const BA_FARM_JOB_FAILED: u32 = 4;

pub const BA_FARM_EVENT_NONE: u32 = 0;
pub const BA_FARM_EVENT_PEER_JOINED: u32 = 1;
pub const BA_FARM_EVENT_PEER_LEFT: u32 = 2;
pub const BA_FARM_EVENT_PEER_STATE_CHANGED: u32 = 3;
pub const BA_FARM_EVENT_JOB_PROGRESS: u32 = 4;
pub const BA_FARM_EVENT_FRAME_VERIFIED: u32 = 5;
pub const BA_FARM_EVENT_LEASE_GRANTED: u32 = 6;
pub const BA_FARM_EVENT_LEASE_RECLAIMED: u32 = 7;
pub const BA_FARM_EVENT_ERROR: u32 = 8;
pub const BA_FARM_EVENT_CLOSED: u32 = 9;

pub const BA_FARM_POD_PENDING: u32 = 0;
pub const BA_FARM_POD_RUNNING: u32 = 1;
pub const BA_FARM_POD_IDLE: u32 = 2;
pub const BA_FARM_POD_BUSY: u32 = 3;
pub const BA_FARM_POD_RETIRING: u32 = 4;
pub const BA_FARM_POD_UNHEALTHY: u32 = 5;
pub const BA_FARM_POD_TERMINATED: u32 = 6;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BaBytes {
    pub data: *mut u8,
    pub len: usize,
    pub capacity: usize,
}

impl Default for BaBytes {
    fn default() -> Self {
        Self {
            data: ptr::null_mut(),
            len: 0,
            capacity: 0,
        }
    }
}

impl BaBytes {
    pub(crate) fn from_vec(bytes: Vec<u8>) -> Self {
        if bytes.is_empty() {
            return Self::default();
        }
        let mut boxed = bytes.into_boxed_slice();
        let len = boxed.len();
        let data = boxed.as_mut_ptr();
        std::mem::forget(boxed);
        Self {
            data,
            len,
            capacity: len,
        }
    }
}

/// # Safety
/// `bytes` must point to a writable, aligned `BaBytes` initialized to zero or returned by Baku.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bytes_free(bytes: *mut BaBytes) -> BaStatus {
    boundary(|| {
        let slot = pointer(bytes)?;
        let current = unsafe { slot.read() };
        if current.data.is_null() {
            if current.len != 0 || current.capacity != 0 {
                return Err(invalid("corrupt null BaBytes length or capacity"));
            }
            return Ok(());
        }
        if current.capacity == 0
            || current.len > current.capacity
            || current.capacity > isize::MAX as usize
        {
            return Err(invalid("invalid BaBytes capacity"));
        }
        unsafe {
            slot.write(BaBytes::default());
            drop(Box::from_raw(ptr::slice_from_raw_parts_mut(
                current.data,
                current.capacity,
            )));
        }
        Ok(())
    })
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct BaHash32 {
    pub bytes: [u8; 32],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaFarmCloudProviderConfig {
    pub name: *const c_char,
    pub kind: *const c_char,
    pub api_origin: *const c_char,
    pub api_key: *const c_char,
    pub api_key_env: *const c_char,
    pub worker_image: *const c_char,
    pub network_volume_id: *const c_char,
    pub volume_mount_path: *const c_char,
    pub budget_cap_micro_usd: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaFarmHomeConfig {
    pub runtime_dir: *const c_char,
    pub bind_port: u16,
    pub loopback_only: u8,
    pub enable_relay: u8,
    pub enable_mdns: u8,
    pub local_worker: u8,
    pub reserved: u16,
    pub device: u32,
    pub cpu_threads: u32,
    pub cache_budget_bytes: u64,
    pub shared_cache_dir: *const c_char,
    pub worker_binary: *const c_char,
    pub cloud_providers: *const BaFarmCloudProviderConfig,
    pub cloud_provider_count: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaFarmWorkerConfig {
    pub runtime_dir: *const c_char,
    pub hostname: *const c_char,
    pub invite_ticket: *const c_char,
    pub home_farm: BaFarm,
    pub loopback_only: u8,
    pub enable_relay: u8,
    pub enable_mdns: u8,
    pub reserved: u8,
    pub device: u32,
    pub cpu_threads: u32,
    pub reserved2: u32,
    pub cache_budget_bytes: u64,
    pub shared_cache_dir: *const c_char,
    pub worker_binary: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaFarmEndpointInfo {
    pub node_id: BaHash32,
    pub node_id_hex: *mut c_char,
    pub endpoint_addr: *mut c_char,
    pub bound_port: u16,
    pub role: u16,
    pub flags: u32,
    pub runtime_dir: *mut c_char,
    pub watch_sock_path: *mut c_char,
    pub control_sock_path: *mut c_char,
    pub cap_path: *mut c_char,
    pub auth_token: [u8; 32],
    pub invite_ticket: *mut c_char,
}

impl Default for BaFarmEndpointInfo {
    fn default() -> Self {
        Self {
            node_id: BaHash32::default(),
            node_id_hex: ptr::null_mut(),
            endpoint_addr: ptr::null_mut(),
            bound_port: 0,
            role: 0,
            flags: 0,
            runtime_dir: ptr::null_mut(),
            watch_sock_path: ptr::null_mut(),
            control_sock_path: ptr::null_mut(),
            cap_path: ptr::null_mut(),
            auth_token: [0; 32],
            invite_ticket: ptr::null_mut(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaFarmPeer {
    pub peer_id: BaHash32,
    pub abi_tag: BaHash32,
    pub peer_id_hex: *mut c_char,
    pub hostname: *mut c_char,
    pub gpu_name: *mut c_char,
    pub provider: *mut c_char,
    pub role: u32,
    pub state: u32,
    pub device: u32,
    pub cpu_threads: u32,
    pub vram_mib: u64,
    pub rtt_ms: f64,
    pub active_leases: u32,
    pub reserved: u32,
    pub cache_used_bytes: u64,
    pub cache_hit_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BaFarmWatchEvent {
    pub kind: u32,
    pub peer_state: u32,
    pub job_id: BaFarmJob,
    pub peer_id: BaHash32,
    pub frame: i32,
    pub completed_frames: u32,
    pub total_frames: u32,
    pub error_code: u32,
    pub timestamp_ms: u64,
    pub elapsed_ms: u64,
    pub payload_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaFarmBsg1Frame {
    pub frame: i32,
    pub reserved: u32,
    pub descriptor: *const u8,
    pub descriptor_len: usize,
    pub arena: *const u8,
    pub arena_len: usize,
    pub descriptor_path: *const c_char,
    pub arena_path: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaFarmSceneDesc {
    pub blend_path: *const c_char,
    pub blend_data: *const u8,
    pub blend_len: usize,
    pub bsg_descriptor_path: *const c_char,
    pub bsg_arena_path: *const c_char,
    pub bsg_descriptor: *const u8,
    pub bsg_descriptor_len: usize,
    pub bsg_arena: *const u8,
    pub bsg_arena_len: usize,
    pub bsg_frames: *const BaFarmBsg1Frame,
    pub bsg_frame_count: usize,
    pub frames: *const i32,
    pub frame_count: usize,
    pub frame_start: i32,
    pub frame_end: i32,
    pub frame_step: i32,
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    pub device: u32,
    pub calibration_mode: u32,
    pub cloud_only: u8,
    pub force_cloud: u8,
    pub denoise: u8,
    pub output_format: u8,
    pub chunk_size: u32,
    pub reserved: u32,
    pub output_dir: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BaFarmJobStatus {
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
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BaFarmFrameEvent {
    pub job_id: BaFarmJob,
    pub frame: i32,
    pub ordinal: u32,
    pub worker_id: BaHash32,
    pub sha256: BaHash32,
    pub byte_len: u64,
    pub elapsed_ms: u64,
    pub verified_frames: u64,
    pub total_frames: u64,
}

pub type BaFarmFrameCallback =
    Option<unsafe extern "C" fn(event: *const BaFarmFrameEvent, user_data: *mut c_void)>;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaFarmCloudPod {
    pub pod_id: *mut c_char,
    pub provider: *mut c_char,
    pub name: *mut c_char,
    pub gpu_sku: *mut c_char,
    pub region: *mut c_char,
    pub network_volume_id: *mut c_char,
    pub worker_image: *mut c_char,
    pub gpu_count: u32,
    pub state: u32,
    pub rate_micro_usd_hr: u64,
    pub uptime_s: u64,
    pub peer_id: BaHash32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaFarmCloudScaleDesc {
    pub provider: *const c_char,
    pub gpu_sku: *const c_char,
    pub count: u32,
    pub gpus_per_pod: u32,
    pub regions: *const *const c_char,
    pub region_count: usize,
    pub network_volume_id: *const c_char,
    pub volume_mount_path: *const c_char,
    pub worker_image: *const c_char,
    pub disk_gb: u32,
    pub max_lifetime_s: u32,
    pub budget_cap_micro_usd: u64,
}

// Compile-time ABI layout verification on 64-bit platforms.
#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<BaBytes>() == 24);
    assert!(size_of::<BaHash32>() == 32);
    assert!(size_of::<BaFarmEndpointInfo>() == 128);
    assert!(size_of::<BaFarmPeer>() == 152);
    assert!(size_of::<BaFarmWatchEvent>() == 88);
    assert!(size_of::<BaFarmJobStatus>() == 72);
    assert!(size_of::<BaFarmFrameEvent>() == 112);
    assert!(size_of::<BaFarmCloudPod>() == 112);
};

pub(crate) fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

pub(crate) fn alloc_cstr(s: &str) -> *mut c_char {
    let clean = if s.contains('\0') {
        s.replace('\0', " ")
    } else {
        s.to_owned()
    };
    CString::new(clean).unwrap_or_default().into_raw()
}

pub(crate) unsafe fn free_cstr(p: *mut c_char) {
    if !p.is_null() {
        unsafe {
            drop(CString::from_raw(p));
        }
    }
}

/// Optional NUL-terminated UTF-8 string: `NULL` or `""` yields `Ok(None)`.
pub(crate) unsafe fn opt_cstr(p: *const c_char) -> Result<Option<String>> {
    if p.is_null() {
        return Ok(None);
    }
    pointer(p.cast_mut())?;
    let s = unsafe { CStr::from_ptr(p) }
        .to_str()
        .map_err(|_| invalid("invalid UTF-8"))?;
    if s.is_empty() {
        Ok(None)
    } else {
        Ok(Some(s.to_owned()))
    }
}

/// Required non-null, non-empty NUL-terminated UTF-8 string.
pub(crate) unsafe fn req_cstr(p: *const c_char, what: &str) -> Result<String> {
    unsafe { opt_cstr(p) }?.ok_or_else(|| invalid(&format!("missing {what}")))
}

/// Validated byte slice from `(ptr, len)`. `(NULL, 0)` is accepted as `&[]`.
pub(crate) unsafe fn raw_slice<'a>(data: *const u8, len: usize) -> Result<&'a [u8]> {
    if len == 0 {
        return Ok(&[]);
    }
    if len > isize::MAX as usize {
        return Err(invalid("buffer length exceeds address space"));
    }
    let ptr = pointer(data.cast_mut())?;
    Ok(unsafe { std::slice::from_raw_parts(ptr.as_ptr(), len) })
}

pub(crate) fn device_from_abi(code: u32) -> Result<ba_farm::Device> {
    Ok(match code {
        BA_FARM_DEVICE_CPU => ba_farm::Device::Cpu,
        BA_FARM_DEVICE_OPTIX => ba_farm::Device::Optix,
        BA_FARM_DEVICE_CUDA => ba_farm::Device::Cuda,
        BA_FARM_DEVICE_HIP => ba_farm::Device::Hip,
        BA_FARM_DEVICE_ONEAPI => ba_farm::Device::Oneapi,
        BA_FARM_DEVICE_METAL => ba_farm::Device::Metal,
        BA_FARM_DEVICE_AUTO => default_host_device(),
        _ => return Err(invalid("unknown BaFarmDevice")),
    })
}

pub(crate) fn device_to_abi(device: ba_farm::Device) -> u32 {
    match device {
        ba_farm::Device::Cpu => BA_FARM_DEVICE_CPU,
        ba_farm::Device::Optix => BA_FARM_DEVICE_OPTIX,
        ba_farm::Device::Cuda => BA_FARM_DEVICE_CUDA,
        ba_farm::Device::Hip => BA_FARM_DEVICE_HIP,
        ba_farm::Device::Oneapi => BA_FARM_DEVICE_ONEAPI,
        ba_farm::Device::Metal => BA_FARM_DEVICE_METAL,
    }
}

pub(crate) fn device_from_str(name: &str) -> u32 {
    ba_farm::Device::from_backend(name)
        .map(device_to_abi)
        .unwrap_or(BA_FARM_DEVICE_CPU)
}

pub(crate) fn default_host_device() -> ba_farm::Device {
    #[cfg(target_os = "macos")]
    {
        if ba_protocol::platform::usable_gpu_device().is_some() {
            return ba_farm::Device::Metal;
        }
    }
    ba_farm::Device::Cpu
}

pub(crate) fn calibration_from_abi(code: u32) -> Result<ba_protocol::farm::Calibration> {
    Ok(match code {
        BA_FARM_CALIBRATION_DEFAULT => ba_protocol::farm::Calibration::Default,
        BA_FARM_CALIBRATION_STRICT => ba_protocol::farm::Calibration::Strict,
        BA_FARM_CALIBRATION_OFF => ba_protocol::farm::Calibration::Off,
        _ => return Err(invalid("unknown BaFarmCalibration")),
    })
}

pub(crate) fn peer_state_from_str(state: &str, quarantined: bool) -> u32 {
    if quarantined {
        return BA_FARM_PEER_QUARANTINED;
    }
    match state {
        "idle" | "reserved" => BA_FARM_PEER_IDLE,
        "rendering" | "busy" | "staging" | "calibrating" => BA_FARM_PEER_BUSY,
        s if ba_protocol::farm::remote_run::RemoteRunStage::is_active_worker_state(s) => {
            BA_FARM_PEER_BUSY
        }
        "offline" | "disconnected" => BA_FARM_PEER_OFFLINE,
        "failed" | "unavailable" | "quarantined" => BA_FARM_PEER_QUARANTINED,
        "warming" | "pending" => BA_FARM_PEER_WARMING,
        "reconnecting" => BA_FARM_PEER_RECONNECTING,
        "draining" | "yielded" => BA_FARM_PEER_DRAINING,
        _ => BA_FARM_PEER_IDLE,
    }
}

pub(crate) fn host_cpu_threads(configured: u32) -> u32 {
    if configured != 0 {
        return configured;
    }
    std::thread::available_parallelism()
        .map(|n| u32::try_from(n.get()).unwrap_or(u32::MAX))
        .unwrap_or(1)
}

struct WatchQueue {
    events: VecDeque<BaFarmWatchEvent>,
    signaled: bool,
    closed: bool,
}

/// Real kernel-waitable watch subscriber backed by an OS `AF_UNIX` socket pair
/// (`poll`/`select`/`epoll`/`kqueue` on Unix, `WSAPoll`/`select` on Windows)
/// plus a zero-spin `Condvar` for direct `ba_farm_watch_poll` waits.
pub(crate) struct WatchSubscriber {
    rx_fd: transport::Stream,
    tx_fd: Mutex<transport::Stream>,
    queue: Mutex<WatchQueue>,
    cv: Condvar,
}

impl WatchSubscriber {
    pub(crate) fn new() -> Result<Arc<Self>> {
        let (rx_fd, tx_fd) = transport::pair().map_err(io)?;
        rx_fd.set_nonblocking(true).map_err(io)?;
        tx_fd.set_nonblocking(true).map_err(io)?;
        Ok(Arc::new(Self {
            rx_fd,
            tx_fd: Mutex::new(tx_fd),
            queue: Mutex::new(WatchQueue {
                events: VecDeque::new(),
                signaled: false,
                closed: false,
            }),
            cv: Condvar::new(),
        }))
    }

    pub(crate) fn raw_fd(&self) -> i64 {
        #[cfg(unix)]
        {
            use std::os::fd::AsRawFd;
            i64::from(self.rx_fd.as_raw_fd())
        }
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawSocket;
            self.rx_fd.as_raw_socket() as i64
        }
    }

    pub(crate) fn push(&self, event: BaFarmWatchEvent) {
        let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        if q.closed {
            return;
        }
        q.events.push_back(event);
        if !q.signaled {
            if let Ok(mut tx) = self.tx_fd.lock() {
                let _ = tx.write(&[1u8]);
            }
            q.signaled = true;
        }
        self.cv.notify_all();
    }

    pub(crate) fn close(&self) {
        let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        if !q.closed {
            q.closed = true;
            if !q.signaled {
                if let Ok(mut tx) = self.tx_fd.lock() {
                    let _ = tx.write(&[1u8]);
                }
                q.signaled = true;
            }
            self.cv.notify_all();
        }
    }

    pub(crate) fn poll(&self, timeout_ms: i64) -> BaFarmWatchEvent {
        let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        if q.events.is_empty() && !q.closed && timeout_ms != 0 {
            if timeout_ms < 0 {
                while q.events.is_empty() && !q.closed {
                    q = self.cv.wait(q).unwrap_or_else(|e| e.into_inner());
                }
            } else {
                let deadline = Instant::now() + Duration::from_millis(timeout_ms as u64);
                while q.events.is_empty() && !q.closed {
                    let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                        break;
                    };
                    if remaining.is_zero() {
                        break;
                    }
                    let (next_q, timed_out) = self
                        .cv
                        .wait_timeout(q, remaining)
                        .unwrap_or_else(|e| e.into_inner());
                    q = next_q;
                    if timed_out.timed_out() {
                        break;
                    }
                }
            }
        }
        let popped = q.events.pop_front();
        if q.events.is_empty() && !q.closed && q.signaled {
            let mut buf = [0u8; 64];
            let mut rx = &self.rx_fd;
            while matches!(rx.read(&mut buf), Ok(n) if n > 0) {}
            q.signaled = false;
        }
        match popped {
            Some(ev) => ev,
            None if q.closed => BaFarmWatchEvent {
                kind: BA_FARM_EVENT_CLOSED,
                timestamp_ms: now_ms(),
                ..Default::default()
            },
            None => BaFarmWatchEvent {
                kind: BA_FARM_EVENT_NONE,
                timestamp_ms: now_ms(),
                ..Default::default()
            },
        }
    }
}

#[derive(Default)]
pub(crate) struct EventHub {
    subscribers: Mutex<Vec<Weak<WatchSubscriber>>>,
}

impl EventHub {
    pub(crate) fn subscribe(&self) -> Result<Arc<WatchSubscriber>> {
        let sub = WatchSubscriber::new()?;
        let mut list = self.subscribers.lock().unwrap_or_else(|e| e.into_inner());
        list.retain(|w| w.strong_count() > 0);
        list.push(Arc::downgrade(&sub));
        Ok(sub)
    }

    pub(crate) fn emit(&self, mut event: BaFarmWatchEvent) {
        if event.timestamp_ms == 0 {
            event.timestamp_ms = now_ms();
        }
        let live: Vec<Arc<WatchSubscriber>> = {
            let mut list = self.subscribers.lock().unwrap_or_else(|e| e.into_inner());
            let mut active = Vec::with_capacity(list.len());
            list.retain(|w| match w.upgrade() {
                Some(s) => {
                    active.push(s);
                    true
                }
                None => false,
            });
            active
        };
        for sub in live {
            sub.push(event);
        }
    }

    pub(crate) fn close_all(&self) {
        let live: Vec<Arc<WatchSubscriber>> = {
            let mut list = self.subscribers.lock().unwrap_or_else(|e| e.into_inner());
            list.drain(..).filter_map(|w| w.upgrade()).collect()
        };
        for sub in live {
            sub.close();
        }
    }
}
