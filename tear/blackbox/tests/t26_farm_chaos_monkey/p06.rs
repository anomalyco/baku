//! T26 p06: extended Chaos Monkey black-box scenarios (A-E).
//!
//! A: real p2p-relay + rootless LD_PRELOAD UDP gate: relay path with STUN srflx,
//!    then live relay -> direct upgrade via real NeedIceRestart/me_restart_ice.
//! B: real p2p-relay backpressure on multi-MiB fan-out + cwnd limit adaptation.
//! C: straggler work stealing, speculative leases, staging rebalance, no overwrite.
//! D: Cycles worker exit 89 + SIGKILL crash recovery + bounded failure contracts.
//! E: cloud-mock provider outage, lease-expiry rollover, outage during farm down.

use crate::farm_deep_common::cloud_mock::{
    Api, CloudMock, DeleteFault, assert_redacted, farm_down, farm_reconcile, farm_status,
    farm_up, install_lab, new_cloud_home, no_held_use_locks, no_use_locks, read_ledger,
};
use crate::farm_deep_common::*;
use ba_tear_bb::locks::process_alive;
use ba_tear_bb::oracles::image_diff;
use ba_tear_bb::{
    Bins, CmdOut, FarmCluster, FarmNode, HttpAction, HttpResponse, Sandbox, SandboxOpts,
    require_blood, require_cloud_mock, require_cycles, run_command, wait_until, wait_until_some,
};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream, UdpSocket};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::io::AsRawFd;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const RENDER_W: u32 = 128;
const RENDER_H: u32 = 128;
const PACKED_SCENE_LAST: u32 = 7;

// ---------------------------------------------------------------------------
// Shared test helpers
// ---------------------------------------------------------------------------

fn sequence_params(
    out_dir: &Path,
    frames: &[i32],
    width: u32,
    height: u32,
    worker: Option<&str>,
) -> Value {
    let mut params = json!({
        "out_dir": path_str(out_dir),
        "frames": frames,
        "width": width,
        "height": height,
        "samples": 1u32,
        "engine": "CYCLES",
        "device": "CPU",
    });
    if let Some(id) = worker {
        params["worker"] = json!(id);
    }
    params
}

fn run_ba_args(sb: &Sandbox, args: &[&str], timeout: Duration, prop: &str) -> CmdOut {
    let mut cmd = sb.ba_cmd();
    cmd.args(args);
    run_command(cmd, None, timeout).unwrap_or_else(|e| panic!("{prop}: spawn ba {args:?}: {e:#}"))
}

fn run_ba_json_cmd(
    sb: &Sandbox,
    session: &str,
    command: &str,
    params: &Value,
    extra: &[&str],
    timeout: Duration,
    prop: &str,
) -> CmdOut {
    let payload = params.to_string();
    let mut cmd = sb.ba_cmd();
    cmd.arg("--session")
        .arg(session)
        .arg(command)
        .args(["--json", payload.as_str()])
        .args(extra);
    run_command(cmd, None, timeout)
        .unwrap_or_else(|e| panic!("{prop}: spawn {command}: {e:#}"))
}

fn parse_child_result(text: &str, prop: &str) -> Value {
    let trimmed = text.trim();
    let value = serde_json::from_str::<Value>(trimmed)
        .unwrap_or_else(|e| panic!("{prop}: child stdout is not JSON: {e:#}\n{text}"));
    if value.get("ok").and_then(Value::as_bool) == Some(true)
        && let Some(result) = value.get("result")
    {
        return result.clone();
    }
    value
}

fn local_oracle_scene(
    scene: &str,
    frames: &[i32],
    width: u32,
    height: u32,
    prop: &str,
) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("tempdir for local oracle");
    let local = Sandbox::new("p06-oracle").unwrap_or_else(|e| panic!("{prop}: local sandbox: {e:#}"));
    install_scene(&local, "film", prop, scene);
    let out = local
        .ba_json(
            "film",
            "render.sequence",
            &sequence_params(dir.path(), frames, width, height, None),
        )
        .unwrap_or_else(|e| panic!("{prop}: local oracle render: {e:#}"));
    let result = ok_json(&out, prop);
    assert_eq!(
        result["frames_rendered"].as_u64(),
        Some(frames.len() as u64),
        "{prop}: local oracle did not render every frame: {result}"
    );
    dir
}

fn local_oracle_blend_bytes(
    packed_blend: &[u8],
    frames: &[i32],
    width: u32,
    height: u32,
    prop: &str,
) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("tempdir for local packed oracle");
    let local = Sandbox::new("p06-oracle-packed")
        .unwrap_or_else(|e| panic!("{prop}: local packed sandbox: {e:#}"));
    let blend = local.work_dir.join("packed.blend");
    fs::write(&blend, packed_blend).expect("write packed.blend to oracle sandbox");
    open_blend(&local, "film", prop, &blend);
    let out = local
        .ba_json(
            "film",
            "render.sequence",
            &sequence_params(dir.path(), frames, width, height, None),
        )
        .unwrap_or_else(|e| panic!("{prop}: local packed oracle render: {e:#}"));
    let result = ok_json(&out, prop);
    assert_eq_frames(&result, frames.len(), prop, "local packed oracle");
    dir
}

fn assert_eq_frames(result: &Value, expected: usize, prop: &str, label: &str) {
    assert_eq!(
        result["frames_rendered"].as_u64(),
        Some(expected as u64),
        "{prop}: {label} frames_rendered: {result}"
    );
}

fn verify_frame_dir(dir: &Path, frames: &[i32], width: u32, height: u32, prop: &str) {
    assert_files(dir, &frame_names(frames, "png"), prop);
    let mut hashes = BTreeSet::new();
    for &frame in frames {
        let path = dir.join(format!("frame_{frame:04}.png"));
        check_png(&path, width, height, prop);
        let meta = frame_meta(&path)
            .unwrap_or_else(|e| panic!("{prop}: frame_meta {}: {e:#}", path.display()));
        assert!(
            hashes.insert(meta.sha256),
            "{prop}: duplicate frame hash at frame {frame} in {}",
            dir.display()
        );
    }
}

fn verify_oracle_parity(
    dir: &Path,
    oracle: &Path,
    frames: &[i32],
    width: u32,
    height: u32,
    prop: &str,
) {
    for &frame in frames {
        let name = format!("frame_{frame:04}.png");
        let got = check_png(&dir.join(&name), width, height, prop);
        let want = check_png(&oracle.join(&name), width, height, prop);
        let diff = image_diff(&got, &want)
            .unwrap_or_else(|e| panic!("{prop}: image_diff frame {frame}: {e:#}"));
        assert!(
            diff.mae <= 1.0,
            "{prop}: frame {frame} differs from local oracle (mae={:.3})",
            diff.mae
        );
        assert!(
            diff.max_err <= 32,
            "{prop}: frame {frame} max_err {} > 32",
            diff.max_err
        );
        assert!(
            diff.changed_frac <= 0.05,
            "{prop}: frame {frame} changed_frac {:.4} > 0.05",
            diff.changed_frac
        );
    }
}

fn snapshot_valid_pngs(
    dir: &Path,
    width: u32,
    height: u32,
    prop: &str,
) -> BTreeMap<String, FrameMeta> {
    let mut out = BTreeMap::new();
    for name in dir_entries(dir) {
        if name.starts_with('.') {
            continue;
        }
        assert!(
            !name.contains(".part") && !name.ends_with(".tmp") && !name.starts_with(".tmp"),
            "{prop}: visible temporary file {name} in {}",
            dir.display()
        );
        if !name.ends_with(".png") {
            continue;
        }
        let path = dir.join(&name);
        check_png(&path, width, height, prop);
        let meta = frame_meta(&path)
            .unwrap_or_else(|e| panic!("{prop}: frame_meta {}: {e:#}", path.display()));
        out.insert(name, meta);
    }
    out
}

fn lane_verified(job: &Value, wid: &str) -> u64 {
    job["lanes"].as_array().map_or(0, |lanes| {
        lanes
            .iter()
            .filter(|lane| lane["id"].as_str() == Some(wid))
            .map(|lane| lane["verified"].as_u64().unwrap_or(0))
            .sum()
    })
}

fn verify_partition(job: &Value, total: u64, prop: &str) {
    let home_frames = job["home_frames"].as_u64().unwrap_or(0);
    let lane_sum: u64 = job["lanes"].as_array().map_or(0, |lanes| {
        lanes
            .iter()
            .map(|lane| lane["verified"].as_u64().unwrap_or(0))
            .sum()
    });
    assert_eq!(
        home_frames + lane_sum,
        total,
        "{prop}: home_frames + lanes must partition total: {job}"
    );
}

fn wait_worker_idle_empty(home: &FarmNode, wid: &str, timeout: Duration, prop: &str) -> Value {
    wait_worker_state(
        home,
        wid,
        timeout,
        &format!("worker {wid} idle with empty lease"),
        prop,
        |w| {
            w.is_some_and(|row| {
                row["state"].as_str() == Some("idle")
                    && row["leased"].as_array().is_some_and(Vec::is_empty)
            })
        },
    )
}

fn assert_no_sandbox_zombies(sb: &Sandbox, timeout: Duration, prop: &str) {
    let mut last = Vec::new();
    wait_until(
        timeout,
        Duration::from_millis(40),
        &format!("{prop}: no zombie processes in sandbox {}", sb.id),
        || {
            last = sandbox_pids(sb)
                .into_iter()
                .filter(|&pid| is_pid_zombie(pid))
                .collect();
            last.is_empty()
        },
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}; zombies={last:?}"));
}

#[cfg(target_os = "linux")]
fn worker_local_row(node: &FarmNode, wid: &str, prop: &str) -> Value {
    let status = node
        .status()
        .unwrap_or_else(|e| panic!("{prop}: worker status on {}: {e:#}", node.name));
    let rows = status
        .pointer("/farm/workers")
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("{prop}: worker status missing /farm/workers: {status}"));
    rows.iter()
        .find(|row| row["id"].as_str() == Some(wid))
        .or_else(|| rows.first())
        .cloned()
        .unwrap_or_else(|| panic!("{prop}: worker status has no worker rows: {status}"))
}

#[cfg(target_os = "linux")]
fn home_worker_row(home: &FarmNode, wid: &str, prop: &str) -> Value {
    let status = home
        .status()
        .unwrap_or_else(|e| panic!("{prop}: home status on {}: {e:#}", home.name));
    farm_worker(&status, wid)
        .cloned()
        .unwrap_or_else(|| panic!("{prop}: home status missing worker {wid}: {status}"))
}

fn assert_worker_row_keys(row: &Value, prop: &str) {
    for key in [
        "path",
        "rtt_ms",
        "rtt_us",
        "path_detail",
        "srflx",
        "ice_gen",
        "ice_restarts",
        "direct_upgrades",
        "relay_failovers",
        "bytes_tx_direct",
        "bytes_tx_relay",
        "bytes_rx_direct",
        "bytes_rx_relay",
        "relay_limits",
        "relay_paused",
        "relay_bp_pauses",
        "relay_bp_resumes",
        "relay_bp_drops",
        "relay_cwnd_bytes",
        "relay_max_cwnd_bytes",
        "relay_rate_limited",
        "relay_fast_rtx",
        "dup_frames_dropped",
        "tx_full_count",
    ] {
        assert!(
            row.get(key).is_some(),
            "{prop}: worker row missing additive key {key}: {row}"
        );
    }
}

fn relay_limits_matches(row: &Value, want_tx: u64, rate: u32, burst: u32, prop: &str) {
    let lim = row.get("relay_limits").unwrap_or(&Value::Null);
    assert!(
        lim.is_object(),
        "{prop}: relay_limits must be an object on relay worker: {row}"
    );
    assert_eq!(
        lim["max_relay_data_bytes"].as_u64(),
        Some(65_536),
        "{prop}: relay_limits.max_relay_data_bytes: {lim}"
    );
    assert_eq_u64(
        lim["max_tx_buf_bytes"].as_u64(),
        want_tx,
        prop,
        "relay_limits.max_tx_buf_bytes",
    );
    assert_eq!(
        lim["rate_per_sec"].as_u64(),
        Some(u64::from(rate)),
        "{prop}: relay_limits.rate_per_sec: {lim}"
    );
    assert_eq!(
        lim["rate_burst"].as_u64(),
        Some(u64::from(burst)),
        "{prop}: relay_limits.rate_burst: {lim}"
    );
}

fn assert_eq_u64(got: Option<u64>, want: u64, prop: &str, label: &str) {
    assert_eq!(got, Some(want), "{prop}: {label}: got {got:?}, want {want}");
}

fn broker_pids_sorted(node: &FarmNode, role: &str, prop: &str) -> Vec<u32> {
    let mut pids = verified_broker_pids(node, role);
    pids.sort_unstable();
    assert!(
        !pids.is_empty(),
        "{prop}: no verified {role} broker on {}",
        node.name
    );
    pids
}

fn assert_broker_unchanged(node: &FarmNode, role: &str, before: &[u32], prop: &str) {
    let mut now = verified_broker_pids(node, role);
    now.sort_unstable();
    assert_eq!(
        now.as_slice(),
        before,
        "{prop}: broker PIDs changed on {}",
        node.name
    );
    for &pid in before {
        assert!(
            process_alive(pid),
            "{prop}: broker pid {pid} died on {}",
            node.name
        );
    }
    for lock in node.broker_lock_paths() {
        assert!(
            ba_tear_bb::locks::is_flock_held(&lock),
            "{prop}: broker lock {} no longer held on {}",
            lock.display(),
            node.name
        );
    }
}

fn lan_ipv4() -> String {
    if let Ok(out) = Command::new("ip")
        .args(["-4", "-o", "addr", "show", "scope", "global"])
        .output()
    {
        let text = String::from_utf8_lossy(&out.stdout);
        for line in text.lines() {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if let Some(i) = parts.iter().position(|p| *p == "inet")
                && let Some(raw) = parts.get(i + 1)
            {
                let ip = raw.split('/').next().unwrap_or("");
                if !ip.is_empty() && !ip.starts_with("127.") {
                    return ip.to_owned();
                }
            }
        }
    }
    if let Ok(out) = Command::new("hostname").arg("-I").output() {
        let text = String::from_utf8_lossy(&out.stdout);
        for token in text.split_whitespace() {
            if !token.is_empty() && !token.starts_with("127.") && !token.contains(':') {
                return token.to_owned();
            }
        }
    }
    if let Ok(sock) = UdpSocket::bind("0.0.0.0:0")
        && sock.connect("192.0.2.1:9").is_ok()
        && let Ok(addr) = sock.local_addr()
    {
        let ip = addr.ip().to_string();
        if !ip.starts_with("127.") {
            return ip;
        }
    }
    panic!("p06: could not determine a non-loopback IPv4 address for relay tests");
}

fn free_udp_port(ip: &str) -> u16 {
    let sock = UdpSocket::bind((ip, 0))
        .unwrap_or_else(|e| panic!("p06: bind ephemeral UDP on {ip}: {e}"));
    sock.local_addr().expect("local UDP port").port()
}

fn closed_local_addr() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind closed-port probe");
    let addr = listener.local_addr().expect("local addr").to_string();
    drop(listener);
    addr
}

// ---------------------------------------------------------------------------
// Real p2p-relay process RAII wrapper
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default, Debug)]
struct RelayStats {
    dropped_data_tx: u64,
    bp_pause: u64,
    bp_resume: u64,
    bp_drop: u64,
}

struct RelayCfg {
    public_ip: String,
    bind_ip: String,
    max_data_tx: u64,
    rate_per_sec: u32,
    rate_burst: u32,
    stats_interval_secs: u64,
    shrink_sndbuf: Option<i32>,
}

impl RelayCfg {
    fn new(ip: &str, max_data_tx: u64) -> Self {
        Self {
            public_ip: ip.to_owned(),
            bind_ip: ip.to_owned(),
            max_data_tx,
            rate_per_sec: 100_000,
            rate_burst: 100_000,
            stats_interval_secs: 1,
            shrink_sndbuf: None,
        }
    }
}

const RELAY_SNDBUF_TUNER_C: &str = r#"
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

typedef int (*listen_fn)(int, int);
typedef int (*accept_fn)(int, struct sockaddr*, socklen_t*);
typedef int (*accept4_fn)(int, struct sockaddr*, socklen_t*, int);
typedef int (*close_fn)(int);
typedef int (*dup2_fn)(int, int);
typedef int (*dup3_fn)(int, int, int);

typedef struct {
    int fd;
    dev_t dev;
    ino_t ino;
} TunedFd;

static listen_fn real_listen_ptr;
static accept_fn real_accept_ptr;
static accept4_fn real_accept4_ptr;
static close_fn real_close_ptr;
static dup2_fn real_dup2_ptr;
static dup3_fn real_dup3_ptr;

static pthread_mutex_t tuner_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t tuner_cv = PTHREAD_COND_INITIALIZER;
static TunedFd tuned_fds[256];
static int tuned_count = 0;
static int tuner_has_fds = 0;
static int tuner_released = 0;
static int tuner_stop = 0;
static int tuner_started = 0;
static pthread_t tuner_th;
static char tuner_release_path[4096];

static void *tuner_watch(void *arg) {
    (void)arg;
    pthread_mutex_lock(&tuner_mu);
    while (!tuner_stop && !tuner_released) {
        struct timespec ts;
        if (clock_gettime(CLOCK_REALTIME, &ts) != 0) break;
        ts.tv_nsec += 5000000L;
        if (ts.tv_nsec >= 1000000000L) {
            ts.tv_sec += 1;
            ts.tv_nsec -= 1000000000L;
        }
        (void)pthread_cond_timedwait(&tuner_cv, &tuner_mu, &ts);
        if (tuner_stop || tuner_released) break;
        pthread_mutex_unlock(&tuner_mu);
        int hit = (access(tuner_release_path, F_OK) == 0);
        pthread_mutex_lock(&tuner_mu);
        if (hit && !tuner_released) {
            int big = 196608;
            tuner_released = 1;
            for (int i = 0; i < tuned_count; i++) {
                struct stat st;
                if (fstat(tuned_fds[i].fd, &st) == 0 &&
                    st.st_dev == tuned_fds[i].dev &&
                    st.st_ino == tuned_fds[i].ino) {
                    (void)setsockopt(tuned_fds[i].fd, SOL_SOCKET, SO_SNDBUF, &big, sizeof(big));
                }
            }
            tuned_count = 0;
            __atomic_store_n(&tuner_has_fds, 0, __ATOMIC_RELEASE);
            break;
        }
    }
    pthread_mutex_unlock(&tuner_mu);
    return NULL;
}

__attribute__((destructor)) static void tuner_fini(void) {
    pthread_mutex_lock(&tuner_mu);
    tuner_stop = 1;
    int join = tuner_started;
    pthread_t th = tuner_th;
    tuner_started = 0;
    pthread_cond_broadcast(&tuner_cv);
    pthread_mutex_unlock(&tuner_mu);
    if (join) (void)pthread_join(th, NULL);
}

static void untune_fd(int fd) {
    pthread_mutex_lock(&tuner_mu);
    for (int i = 0; i < tuned_count; i++) {
        if (tuned_fds[i].fd == fd) {
            tuned_fds[i] = tuned_fds[tuned_count - 1];
            tuned_count -= 1;
            break;
        }
    }
    if (tuned_count == 0) {
        __atomic_store_n(&tuner_has_fds, 0, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&tuner_mu);
}

static void tune_sndbuf(int fd) {
    int sz = __SNDBUF__;
    if (fd < 0 || sz <= 0) return;
    int saved_errno = errno;
    pthread_mutex_lock(&tuner_mu);
    if (!tuner_released && !tuner_stop) {
        (void)setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sz, sizeof(sz));
        struct stat st;
        if (fstat(fd, &st) == 0) {
            int updated = 0;
            for (int i = 0; i < tuned_count; i++) {
                if (tuned_fds[i].fd == fd) {
                    tuned_fds[i].dev = st.st_dev;
                    tuned_fds[i].ino = st.st_ino;
                    updated = 1;
                    break;
                }
            }
            if (!updated && tuned_count < 256) {
                tuned_fds[tuned_count].fd = fd;
                tuned_fds[tuned_count].dev = st.st_dev;
                tuned_fds[tuned_count].ino = st.st_ino;
                tuned_count += 1;
            }
            if (tuned_count > 0) {
                __atomic_store_n(&tuner_has_fds, 1, __ATOMIC_RELEASE);
            }
        }
        if (!tuner_started) {
            const char *p = getenv("BAKU_RELAY_TUNER_RELEASE");
            if (p && p[0] != '\0' && strlen(p) < sizeof(tuner_release_path)) {
                memcpy(tuner_release_path, p, strlen(p) + 1);
                if (pthread_create(&tuner_th, NULL, tuner_watch, NULL) == 0) {
                    tuner_started = 1;
                }
            }
        }
    }
    pthread_mutex_unlock(&tuner_mu);
    errno = saved_errno;
}

int listen(int s, int backlog) {
    listen_fn fn = __atomic_load_n(&real_listen_ptr, __ATOMIC_ACQUIRE);
    if (!fn) {
        fn = (listen_fn)dlsym(RTLD_NEXT, "listen");
        __atomic_store_n(&real_listen_ptr, fn, __ATOMIC_RELEASE);
    }
    int rc = fn(s, backlog);
    if (rc == 0) tune_sndbuf(s);
    return rc;
}

int accept(int s, struct sockaddr *addr, socklen_t *len) {
    accept_fn fn = __atomic_load_n(&real_accept_ptr, __ATOMIC_ACQUIRE);
    if (!fn) {
        fn = (accept_fn)dlsym(RTLD_NEXT, "accept");
        __atomic_store_n(&real_accept_ptr, fn, __ATOMIC_RELEASE);
    }
    int fd = fn(s, addr, len);
    if (fd >= 0) tune_sndbuf(fd);
    return fd;
}

int accept4(int s, struct sockaddr *addr, socklen_t *len, int flags) {
    accept4_fn fn = __atomic_load_n(&real_accept4_ptr, __ATOMIC_ACQUIRE);
    if (!fn) {
        fn = (accept4_fn)dlsym(RTLD_NEXT, "accept4");
        __atomic_store_n(&real_accept4_ptr, fn, __ATOMIC_RELEASE);
    }
    int fd = fn(s, addr, len, flags);
    if (fd >= 0) tune_sndbuf(fd);
    return fd;
}

int close(int fd) {
    close_fn fn = __atomic_load_n(&real_close_ptr, __ATOMIC_ACQUIRE);
    if (!fn) {
        fn = (close_fn)dlsym(RTLD_NEXT, "close");
        __atomic_store_n(&real_close_ptr, fn, __ATOMIC_RELEASE);
    }
    if (fd >= 0 && __atomic_load_n(&tuner_has_fds, __ATOMIC_ACQUIRE)) {
        untune_fd(fd);
    }
    return fn(fd);
}

int dup2(int oldfd, int newfd) {
    dup2_fn fn = __atomic_load_n(&real_dup2_ptr, __ATOMIC_ACQUIRE);
    if (!fn) {
        fn = (dup2_fn)dlsym(RTLD_NEXT, "dup2");
        __atomic_store_n(&real_dup2_ptr, fn, __ATOMIC_RELEASE);
    }
    if (newfd >= 0 && newfd != oldfd && __atomic_load_n(&tuner_has_fds, __ATOMIC_ACQUIRE)) {
        untune_fd(newfd);
    }
    return fn(oldfd, newfd);
}

int dup3(int oldfd, int newfd, int flags) {
    dup3_fn fn = __atomic_load_n(&real_dup3_ptr, __ATOMIC_ACQUIRE);
    if (!fn) {
        fn = (dup3_fn)dlsym(RTLD_NEXT, "dup3");
        __atomic_store_n(&real_dup3_ptr, fn, __ATOMIC_RELEASE);
    }
    if (newfd >= 0 && newfd != oldfd && __atomic_load_n(&tuner_has_fds, __ATOMIC_ACQUIRE)) {
        untune_fd(newfd);
    }
    return fn(oldfd, newfd, flags);
}
"#;

struct RelayServer {
    child: Child,
    pid: u32,
    log_path: PathBuf,
    ws_addr: String,
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    turn_port: u16,
    tuner_release_path: Option<PathBuf>,
    _dir: tempfile::TempDir,
}

impl RelayServer {
    fn start(bin: &Path, cfg: &RelayCfg) -> Result<Self, String> {
        let base = Bins::locate().map_err(|e| format!("locate bins: {e:#}"))?;
        let dir = tempfile::Builder::new()
            .prefix("p06-relay-")
            .tempdir_in(&base.tmp_base)
            .map_err(|e| format!("create relay temp dir: {e:#}"))?;
        let log_path = dir.path().join("p2p-relay.log");
        let log = File::create(&log_path).map_err(|e| format!("create relay log: {e:#}"))?;
        let log2 = log.try_clone().map_err(|e| format!("clone relay log: {e:#}"))?;
        let turn_port = free_udp_port(&cfg.bind_ip);
        let auth_secret = format!("{:064x}", 0x1111_1111_1111_1111u64);
        let nonce_secret = format!("{:064x}", 0x2222_2222_2222_2222u64);
        let tuner_so = if let Some(sndbuf) = cfg.shrink_sndbuf {
            let tuner_c = dir.path().join("relay_sndbuf_tuner.c");
            let tuner_so = dir.path().join("relay_sndbuf_tuner.so");
            let source = RELAY_SNDBUF_TUNER_C.replace("__SNDBUF__", &sndbuf.to_string());
            fs::write(&tuner_c, source).map_err(|e| format!("write relay tuner: {e:#}"))?;
            let out = Command::new("cc")
                .args(["-O2", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror", "-o"])
                .arg(&tuner_so)
                .arg(&tuner_c)
                .args(["-ldl", "-lpthread"])
                .output()
                .map_err(|e| format!("spawn cc for relay tuner: {e:#}"))?;
            if !out.status.success() {
                return Err(format!(
                    "cc failed for relay tuner:\nstdout: {}\nstderr: {}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
            Some(tuner_so)
        } else {
            None
        };
        let mut cmd = Command::new(bin);
        cmd.env_clear();
        let tuner_release_path = if let Some(ref tuner) = tuner_so {
            let rel = dir.path().join("release_sndbuf");
            cmd.env("LD_PRELOAD", tuner);
            cmd.env("BAKU_RELAY_TUNER_RELEASE", &rel);
            Some(rel)
        } else {
            None
        };
        cmd.env("INFERNO_PUBLIC_IP", &cfg.public_ip)
            .env("TURN_AUTH_SECRET", &auth_secret)
            .env("TURN_NONCE_SECRET", &nonce_secret)
            .env("TURN_BIND_IP", &cfg.bind_ip)
            .env("TURN_PORT", turn_port.to_string())
            .env("TURN_PORT_MIN", "49152")
            .env("TURN_PORT_MAX", "65535")
            .env("HTTP_LISTEN_ADDR", format!("{}:0", cfg.bind_ip))
            .env("MAX_CONNS", "1024")
            .env("RELAY_MAX_DATA_TX_BYTES", cfg.max_data_tx.to_string())
            .env("RELAY_RATE_PER_SEC", cfg.rate_per_sec.to_string())
            .env("RELAY_RATE_BURST", cfg.rate_burst.to_string())
            .env("RELAY_STATS_INTERVAL_SECS", cfg.stats_interval_secs.to_string())
            .env("INFERNO_HOSTNAME", "local")
            .stdin(Stdio::null())
            .stdout(Stdio::from(log))
            .stderr(Stdio::from(log2))
            .process_group(0);
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("spawn p2p-relay {}: {e:#}", bin.display()))?;
        let pid = child.id();
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut parsed: Option<(String, u64, u16)> = None;
        while Instant::now() < deadline {
            if let Ok(text) = fs::read_to_string(&log_path)
                && let Some(found) = parse_relay_listen_line(&text)
            {
                parsed = Some(found);
                break;
            }
            if let Ok(Some(status)) = child.try_wait() {
                let log_text = fs::read_to_string(&log_path).unwrap_or_default();
                return Err(format!(
                    "p2p-relay exited early ({status:?}) before listening:\n{log_text}"
                ));
            }
            thread::sleep(Duration::from_millis(20));
        }
        let Some((ws_addr, max_data_tx, announced_turn_port)) = parsed else {
            let log_text = fs::read_to_string(&log_path).unwrap_or_default();
            let _ = kill_pgid(pid);
            let _ = child.wait();
            return Err(format!(
                "p2p-relay did not print listening banner within 10s:\n{log_text}"
            ));
        };
        assert_eq!(
            max_data_tx, cfg.max_data_tx,
            "p2p-relay advertised max_data_tx={max_data_tx}, expected {}",
            cfg.max_data_tx
        );
        let relay = Self {
            child,
            pid,
            log_path,
            ws_addr,
            turn_port: if announced_turn_port != 0 {
                announced_turn_port
            } else {
                turn_port
            },
            tuner_release_path,
            _dir: dir,
        };
        relay.wait_health();
        Ok(relay)
    }

    #[cfg(target_os = "linux")]
    fn ws_url(&self) -> String {
        format!("http://{}", self.ws_addr)
    }

    fn ws_addr(&self) -> &str {
        &self.ws_addr
    }

    #[cfg(target_os = "linux")]
    fn stun_addr(&self) -> String {
        let host = self
            .ws_addr
            .rsplit_once(':')
            .map_or(self.ws_addr.as_str(), |(h, _)| h);
        format!("{host}:{}", self.turn_port)
    }

    #[cfg(target_os = "linux")]
    fn turn_port(&self) -> u16 {
        self.turn_port
    }

    fn health_ok(&self) -> bool {
        let Ok(addr) = self.ws_addr.parse::<SocketAddr>() else {
            return false;
        };
        let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(500)) else {
            return false;
        };
        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
        if stream
            .write_all(b"GET /health HTTP/1.1\r\nHost: local\r\nConnection: close\r\n\r\n")
            .is_err()
        {
            return false;
        }
        let mut buf = String::new();
        let _ = stream.read_to_string(&mut buf);
        buf.contains("200 OK")
    }

    fn wait_health(&self) {
        wait_until(
            Duration::from_secs(10),
            Duration::from_millis(20),
            &format!("p2p-relay /health at {}", self.ws_addr),
            || self.health_ok(),
        )
        .unwrap_or_else(|e| panic!("p06: {e:#}"));
    }

    fn stats(&self) -> RelayStats {
        let text = fs::read_to_string(&self.log_path).unwrap_or_default();
        let mut out = RelayStats::default();
        for line in text.lines() {
            let Some(rest) = line.strip_prefix("p2p-relay stats:") else {
                continue;
            };
            for token in rest.split_whitespace() {
                let Some((key, val)) = token.split_once('=') else {
                    continue;
                };
                let Ok(n) = val.parse::<u64>() else {
                    continue;
                };
                match key {
                    "dropped_data_tx" => out.dropped_data_tx = n,
                    "bp_pause" => out.bp_pause = n,
                    "bp_resume" => out.bp_resume = n,
                    "bp_drop" => out.bp_drop = n,
                    _ => {}
                }
            }
        }
        out
    }

    fn log_text(&self) -> String {
        fs::read_to_string(&self.log_path).unwrap_or_default()
    }

    fn release_small_sndbuf(&self) {
        if let Some(ref path) = self.tuner_release_path {
            let _ = fs::write(path, b"1");
        }
    }
}

fn parse_relay_listen_line(text: &str) -> Option<(String, u64, u16)> {
    for line in text.lines() {
        if !line.contains("p2p-relay listening on ") {
            continue;
        }
        let ws = line
            .split_whitespace()
            .find_map(|t| t.strip_prefix("http/ws="))?;
        let max_data = line
            .split_whitespace()
            .find_map(|t| t.strip_prefix("max_data_tx="))?
            .parse::<u64>()
            .ok()?;
        let udp_port = line
            .split_whitespace()
            .find_map(|t| t.strip_prefix("udp="))
            .and_then(|v| v.rsplit(':').next())
            .and_then(|p| p.parse::<u16>().ok())
            .unwrap_or(0);
        return Some((ws.to_owned(), max_data, udp_port));
    }
    None
}

fn kill_pgid(pid: u32) -> bool {
    if let Ok(pgid) = i32::try_from(pid)
        && pgid > 1
    {
        // SAFETY: p2p-relay leads its own process group.
        unsafe { libc::killpg(pgid, libc::SIGKILL) == 0 }
    } else {
        false
    }
}

impl Drop for RelayServer {
    fn drop(&mut self) {
        let _ = kill_pgid(self.pid);
        let _ = self.child.wait();
    }
}

// ---------------------------------------------------------------------------
// Deterministic TCP throttle/pause proxy between peers and p2p-relay
// ---------------------------------------------------------------------------

struct ProxyShared {
    upstream: Mutex<String>,
    next_idx: AtomicU64,
    accepted: AtomicU64,
    down_rate_bps: AtomicU64,
    throttle_min_idx: AtomicU64,
    small_worker_rcvbuf: bool,
    upstream_socks: Mutex<Vec<(u64, TcpStream)>>,
    bp_pause_seen: AtomicBool,
    bp_resume_seen: AtomicBool,
    stop: AtomicBool,
}

struct TcpThrottleProxy {
    addr: String,
    shared: Arc<ProxyShared>,
    accept_thread: Option<JoinHandle<()>>,
}

impl TcpThrottleProxy {
    fn start(upstream_addr: &str, bind_ip: &str, small_worker_rcvbuf: bool) -> Result<Self, String> {
        let listener = TcpListener::bind((bind_ip, 0))
            .map_err(|e| format!("proxy bind {bind_ip}:0: {e:#}"))?;
        let addr = listener
            .local_addr()
            .map_err(|e| format!("proxy local_addr: {e:#}"))?
            .to_string();
        listener
            .set_nonblocking(true)
            .map_err(|e| format!("proxy nonblocking: {e:#}"))?;
        let shared = Arc::new(ProxyShared {
            upstream: Mutex::new(upstream_addr.to_owned()),
            next_idx: AtomicU64::new(0),
            accepted: AtomicU64::new(0),
            down_rate_bps: AtomicU64::new(0),
            throttle_min_idx: AtomicU64::new(1),
            small_worker_rcvbuf,
            upstream_socks: Mutex::new(Vec::new()),
            bp_pause_seen: AtomicBool::new(false),
            bp_resume_seen: AtomicBool::new(false),
            stop: AtomicBool::new(false),
        });
        let sh = Arc::clone(&shared);
        let accept_thread = thread::spawn(move || {
            while !sh.stop.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((client, _peer)) => {
                        let idx = sh.next_idx.fetch_add(1, Ordering::SeqCst);
                        sh.accepted.fetch_add(1, Ordering::SeqCst);
                        let upstream = sh
                            .upstream
                            .lock()
                            .map(|g| g.clone())
                            .unwrap_or_default();
                        let child_sh = Arc::clone(&sh);
                        let _ = thread::spawn(move || {
                            proxy_connection(client, upstream, idx, child_sh)
                        });
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(20));
                    }
                    Err(_) => break,
                }
            }
        });
        Ok(Self {
            addr,
            shared,
            accept_thread: Some(accept_thread),
        })
    }

    fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    fn accepted(&self) -> u64 {
        self.shared.accepted.load(Ordering::SeqCst)
    }

    fn wait_accepted(&self, count: u64, timeout: Duration, prop: &str) -> u64 {
        let mut last = 0;
        wait_until_some(
            timeout,
            Duration::from_millis(25),
            &format!("{prop}: proxy accepted {count} relay connections"),
            || {
                last = self.accepted();
                (last >= count).then_some(last)
            },
        )
        .unwrap_or_else(|e| panic!("{prop}: {e:#} (accepted={last})"))
    }

    fn set_down_rate_bps(&self, bps: u64) {
        self.shared.down_rate_bps.store(bps, Ordering::SeqCst);
    }

    fn set_worker_rcvbuf(&self, bytes: i32) {
        if let Ok(socks) = self.shared.upstream_socks.lock() {
            for (idx, sock) in socks.iter() {
                if *idx >= 1 {
                    set_sockopt_i32(sock.as_raw_fd(), libc::SOL_SOCKET, libc::SO_RCVBUF, bytes);
                }
            }
        }
    }

    fn bp_pause_seen(&self) -> bool {
        self.shared.bp_pause_seen.load(Ordering::SeqCst)
    }

    fn bp_resume_seen(&self) -> bool {
        self.shared.bp_resume_seen.load(Ordering::SeqCst)
    }

    #[allow(dead_code)]
    fn set_upstream(&self, addr: &str) {
        if let Ok(mut g) = self.shared.upstream.lock() {
            *g = addr.to_owned();
        }
    }
}

impl Drop for TcpThrottleProxy {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        if let Some(handle) = self.accept_thread.take() {
            let _ = handle.join();
        }
    }
}

fn set_sockopt_i32(fd: i32, level: i32, opt: i32, val: i32) {
    let ptr = (&val as *const i32).cast::<libc::c_void>();
    // SAFETY: valid fd and i32 option pointer.
    unsafe {
        let _ = libc::setsockopt(
            fd,
            level,
            opt,
            ptr,
            std::mem::size_of::<i32>() as libc::socklen_t,
        );
    }
}

fn connect_upstream(addr: &str, small_rcvbuf: bool) -> std::io::Result<TcpStream> {
    let sa: SocketAddr = addr
        .parse()
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("{e}")))?;
    let stream = TcpStream::connect_timeout(&sa, Duration::from_secs(5))?;
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_millis(100)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(100)));
    if small_rcvbuf {
        set_sockopt_i32(stream.as_raw_fd(), libc::SOL_SOCKET, libc::SO_RCVBUF, 4096);
    }
    Ok(stream)
}

fn proxy_connection(client: TcpStream, upstream: String, idx: u64, shared: Arc<ProxyShared>) {
    let Ok(upstream_stream) = connect_upstream(&upstream, shared.small_worker_rcvbuf && idx >= 1)
    else {
        let _ = client.shutdown(Shutdown::Both);
        return;
    };
    let _ = client.set_nodelay(true);
    let _ = client.set_read_timeout(Some(Duration::from_millis(100)));
    let _ = client.set_write_timeout(Some(Duration::from_millis(100)));
    let (Ok(up_read), Ok(up_write), Ok(cl_read), Ok(cl_write)) = (
        upstream_stream.try_clone(),
        upstream_stream.try_clone(),
        client.try_clone(),
        client.try_clone(),
    ) else {
        return;
    };
    if let Ok(mut socks) = shared.upstream_socks.lock()
        && let Ok(keep) = upstream_stream.try_clone()
    {
        socks.push((idx, keep));
    }
    let conn_done = Arc::new(AtomicBool::new(false));
    let down_sh = Arc::clone(&shared);
    let down_done = Arc::clone(&conn_done);
    let down_handle = thread::spawn(move || {
        proxy_copy(up_read, cl_write, idx, true, &down_sh, &down_done);
    });
    proxy_copy(cl_read, up_write, idx, false, &shared, &conn_done);
    conn_done.store(true, Ordering::SeqCst);
    let _ = client.shutdown(Shutdown::Both);
    let _ = upstream_stream.shutdown(Shutdown::Both);
    let _ = down_handle.join();
    if let Ok(mut socks) = shared.upstream_socks.lock() {
        socks.retain(|(i, _)| *i != idx);
    }
}

fn write_all_proxy(stream: &mut TcpStream, mut data: &[u8], stop: &AtomicBool) -> bool {
    while !data.is_empty() {
        if stop.load(Ordering::Relaxed) {
            return false;
        }
        match stream.write(data) {
            Ok(0) => return false,
            Ok(n) => data = &data[n..],
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock
                        | std::io::ErrorKind::TimedOut
                        | std::io::ErrorKind::Interrupted
                ) =>
            {
                continue;
            }
            Err(_) => return false,
        }
    }
    true
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Sniffs relay-to-Home WebSocket frames so the test can observe the real
/// binary relay_bp PAUSE/RESUME notifications as soon as they arrive,
/// instead of waiting for the relay's 1 s periodic stats log.
struct WsBpSniffer {
    buf: Vec<u8>,
    started: bool,
}

impl WsBpSniffer {
    fn new() -> Self {
        Self { buf: Vec::new(), started: false }
    }

    fn feed(&mut self, data: &[u8], shared: &ProxyShared) {
        self.buf.extend_from_slice(data);
        if !self.started {
            if let Some(pos) = find_subslice(&self.buf, b"\r\n\r\n") {
                self.buf.drain(..pos + 4);
                self.started = true;
            } else {
                if self.buf.len() > 16_384 {
                    self.buf.clear();
                }
                return;
            }
        }
        loop {
            if self.buf.len() < 2 {
                break;
            }
            let b0 = self.buf[0];
            let b1 = self.buf[1];
            let opcode = b0 & 0x0f;
            let masked = (b1 & 0x80) != 0;
            let mut len = (b1 & 0x7f) as usize;
            let mut off = 2usize;
            if len == 126 {
                if self.buf.len() < 4 {
                    break;
                }
                len = (usize::from(self.buf[2]) << 8) | usize::from(self.buf[3]);
                off = 4;
            } else if len == 127 {
                if self.buf.len() < 10 {
                    break;
                }
                let raw = u64::from_be_bytes([
                    self.buf[2], self.buf[3], self.buf[4], self.buf[5], self.buf[6],
                    self.buf[7], self.buf[8], self.buf[9],
                ]);
                let Ok(n) = usize::try_from(raw) else {
                    self.buf.clear();
                    return;
                };
                len = n;
                off = 10;
            }
            if masked {
                off += 4;
            }
            if self.buf.len() < off + len {
                break;
            }
            let payload = self.buf[off..off + len].to_vec();
            self.buf.drain(..off + len);
            if opcode == 2 && len == 38 && payload[0] == 0x02 {
                let flags = payload[33];
                if flags & 0x01 != 0 {
                    shared.bp_pause_seen.store(true, Ordering::SeqCst);
                }
                if flags & 0x02 != 0 {
                    shared.bp_resume_seen.store(true, Ordering::SeqCst);
                }
            }
        }
    }
}

fn proxy_copy(
    mut reader: TcpStream,
    mut writer: TcpStream,
    idx: u64,
    downstream: bool,
    shared: &ProxyShared,
    conn_done: &AtomicBool,
) {
    let mut buf = [0u8; 16_384];
    let mut sniffer = if downstream && idx == 0 {
        Some(WsBpSniffer::new())
    } else {
        None
    };
    loop {
        if shared.stop.load(Ordering::Relaxed) || conn_done.load(Ordering::SeqCst) {
            break;
        }
        let rate = if downstream
            && idx >= shared.throttle_min_idx.load(Ordering::SeqCst)
        {
            shared.down_rate_bps.load(Ordering::SeqCst)
        } else {
            0
        };
        let max_read = if rate == 0 {
            buf.len()
        } else {
            ((rate / 4).max(256).min(buf.len() as u64)) as usize
        };
        match reader.read(&mut buf[..max_read]) {
            Ok(0) => break,
            Ok(n) => {
                if let Some(ref mut s) = sniffer {
                    s.feed(&buf[..n], shared);
                }
                if !write_all_proxy(&mut writer, &buf[..n], &shared.stop) {
                    break;
                }
                if rate > 0 {
                    let nap_us = (n as u64).saturating_mul(1_000_000) / rate.max(1);
                    thread::sleep(Duration::from_micros(nap_us.min(250_000)));
                }
            }
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock
                        | std::io::ErrorKind::TimedOut
                        | std::io::ErrorKind::Interrupted
                ) =>
            {
                continue;
            }
            Err(_) => break,
        }
    }
    conn_done.store(true, Ordering::SeqCst);
}

// ---------------------------------------------------------------------------
// Rootless LD_PRELOAD UDP gate (Linux) for Scenario A
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
struct UdpGateSo {
    _dir: tempfile::TempDir,
    so_path: PathBuf,
    gate_file: PathBuf,
}

#[cfg(target_os = "linux")]
const UDP_GATE_C: &str = r#"
#define _GNU_SOURCE
#include <dlfcn.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <sys/uio.h>
#include <unistd.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>

typedef ssize_t (*sendto_fn)(int, const void*, size_t, int, const struct sockaddr*, socklen_t);
typedef ssize_t (*sendmsg_fn)(int, const struct msghdr*, int);
typedef int (*sendmmsg_fn)(int, struct mmsghdr*, unsigned int, int);
typedef ssize_t (*send_fn)(int, const void*, size_t, int);

static sendto_fn real_sendto_ptr;
static sendmsg_fn real_sendmsg_ptr;
static sendmmsg_fn real_sendmmsg_ptr;
static send_fn real_send_ptr;

static void resolve_syms(void) {
    if (!real_sendto_ptr) real_sendto_ptr = (sendto_fn)dlsym(RTLD_NEXT, "sendto");
    if (!real_sendmsg_ptr) real_sendmsg_ptr = (sendmsg_fn)dlsym(RTLD_NEXT, "sendmsg");
    if (!real_sendmmsg_ptr) real_sendmmsg_ptr = (sendmmsg_fn)dlsym(RTLD_NEXT, "sendmmsg");
    if (!real_send_ptr) real_send_ptr = (send_fn)dlsym(RTLD_NEXT, "send");
}

static int gate_active(void) {
    const char *p = getenv("BA_CHAOS_UDP_GATE_FILE");
    if (!p || !*p) return 0;
    return access(p, F_OK) == 0;
}

static int is_udp_fd(int fd) {
    int type = 0;
    socklen_t len = sizeof(type);
    if (getsockopt(fd, SOL_SOCKET, SO_TYPE, &type, &len) != 0) return 0;
    return type == SOCK_DGRAM;
}

static unsigned allow_port(void) {
    const char *v = getenv("BA_CHAOS_UDP_ALLOW_PORT");
    if (!v || !*v) return 0;
    return (unsigned)strtoul(v, NULL, 10);
}

static int addr_allowed(const struct sockaddr *sa, socklen_t len) {
    if (!sa) return 1;
    if (sa->sa_family == AF_INET && len >= sizeof(struct sockaddr_in)) {
        const struct sockaddr_in *s = (const struct sockaddr_in *)sa;
        unsigned port = ntohs(s->sin_port);
        unsigned allow = allow_port();
        return port == 53u || (allow != 0u && port == allow);
    }
    if (sa->sa_family == AF_INET6 && len >= sizeof(struct sockaddr_in6)) {
        const struct sockaddr_in6 *s = (const struct sockaddr_in6 *)sa;
        unsigned port = ntohs(s->sin6_port);
        unsigned allow = allow_port();
        return port == 53u || (allow != 0u && port == allow);
    }
    return 1;
}

static int fd_dest_allowed(int fd) {
    struct sockaddr_storage ss;
    socklen_t slen = sizeof(ss);
    memset(&ss, 0, sizeof(ss));
    if (getpeername(fd, (struct sockaddr *)&ss, &slen) != 0) return 0;
    return addr_allowed((const struct sockaddr *)&ss, slen);
}

static int should_drop(int fd, const struct sockaddr *sa, socklen_t salen) {
    if (!gate_active()) return 0;
    if (!is_udp_fd(fd)) return 0;
    if (sa && (sa->sa_family == AF_INET || sa->sa_family == AF_INET6)) {
        return !addr_allowed(sa, salen);
    }
    if (sa && sa->sa_family != AF_INET && sa->sa_family != AF_INET6 && sa->sa_family != AF_UNSPEC) {
        return 0;
    }
    return !fd_dest_allowed(fd);
}

static size_t iov_total(const struct msghdr *msg) {
    if (!msg) return 0;
    size_t total = 0;
    for (size_t i = 0; i < (size_t)msg->msg_iovlen; i++) total += msg->msg_iov[i].iov_len;
    return total;
}

ssize_t sendto(int fd, const void *buf, size_t len, int flags, const struct sockaddr *addr, socklen_t addrlen) {
    resolve_syms();
    if (should_drop(fd, addr, addrlen)) return (ssize_t)len;
    return real_sendto_ptr(fd, buf, len, flags, addr, addrlen);
}

ssize_t sendmsg(int fd, const struct msghdr *msg, int flags) {
    resolve_syms();
    const struct sockaddr *sa = msg ? (const struct sockaddr *)msg->msg_name : NULL;
    socklen_t salen = msg ? msg->msg_namelen : 0;
    if (should_drop(fd, sa, salen)) return (ssize_t)iov_total(msg);
    return real_sendmsg_ptr(fd, msg, flags);
}

int sendmmsg(int fd, struct mmsghdr *msgvec, unsigned int vlen, int flags) {
    resolve_syms();
    if (gate_active() && is_udp_fd(fd) && vlen > 0u) {
        const struct sockaddr *sa = (const struct sockaddr *)msgvec[0].msg_hdr.msg_name;
        socklen_t salen = msgvec[0].msg_hdr.msg_namelen;
        if (should_drop(fd, sa, salen)) return (int)vlen;
    }
    return real_sendmmsg_ptr(fd, msgvec, vlen, flags);
}

ssize_t send(int fd, const void *buf, size_t len, int flags) {
    resolve_syms();
    if (gate_active() && is_udp_fd(fd) && !fd_dest_allowed(fd)) return (ssize_t)len;
    return real_send_ptr(fd, buf, len, flags);
}
"#;

#[cfg(target_os = "linux")]
impl UdpGateSo {
    fn new(tag: &str) -> Result<Self, String> {
        let base = Bins::locate().map_err(|e| format!("locate bins: {e:#}"))?;
        let dir = tempfile::Builder::new()
            .prefix(&format!("p06-gate-{tag}-"))
            .tempdir_in(&base.tmp_base)
            .map_err(|e| format!("create gate dir: {e:#}"))?;
        let c_path = dir.path().join("udp_gate.c");
        let so_path = dir.path().join("udp_gate.so");
        fs::write(&c_path, UDP_GATE_C).map_err(|e| format!("write gate source: {e:#}"))?;
        let out = Command::new("cc")
            .args(["-O2", "-shared", "-fPIC", "-o"])
            .arg(&so_path)
            .arg(&c_path)
            .arg("-ldl")
            .output()
            .map_err(|e| format!("spawn cc for UDP gate: {e:#}"))?;
        if !out.status.success() {
            return Err(format!(
                "cc failed for UDP gate:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        let gate_file = dir.path().join("gate.active");
        Ok(Self {
            _dir: dir,
            so_path,
            gate_file,
        })
    }

    fn enable(&self) {
        fs::write(&self.gate_file, b"1\n").expect("enable UDP gate");
    }

    fn disable(&self) {
        let _ = fs::remove_file(&self.gate_file);
    }

    fn preload_env(&self, turn_port: u16) -> Vec<(String, String)> {
        vec![
            ("LD_PRELOAD".to_owned(), path_str(&self.so_path)),
            (
                "BA_CHAOS_UDP_GATE_FILE".to_owned(),
                path_str(&self.gate_file),
            ),
            ("BA_CHAOS_UDP_ALLOW_PORT".to_owned(), turn_port.to_string()),
        ]
    }
}

// ---------------------------------------------------------------------------
// Fault-injecting bs-cycles-worker runtime (same ABI bytes across nodes)
// ---------------------------------------------------------------------------

struct FaultCyclesRuntime {
    inner: SlowCyclesRuntime,
}

const FAULT_CYCLES_SCRIPT: &str = r#"#!/bin/sh
PATH="/usr/bin:/bin:${PATH:-}"
export PATH
case "${1:-}" in
  --version|--help|--list-devices|--features) exec '@REAL@' "$@" ;;
esac
record_inv() {
  if [ -n "${BAKU_RUNTIME_DIR:-}" ] && [ -d "$BAKU_RUNTIME_DIR" ]; then
    printf '1 %s\n' "$*" >> "$BAKU_RUNTIME_DIR/cycles-invocations" 2>/dev/null || true
  fi
}
inc_count() {
  if [ -n "${BAKU_RUNTIME_DIR:-}" ] && [ -d "$BAKU_RUNTIME_DIR" ]; then
    f="$BAKU_RUNTIME_DIR/cycles-count"
    c=0
    if [ -f "$f" ]; then read -r c < "$f" 2>/dev/null || c=0; fi
    case "$c" in ''|*[!0-9]*) c=0 ;; esac
    printf '%s\n' "$((c + 1))" > "$f" 2>/dev/null || true
  fi
}
take_one() {
  f="$1"
  [ -f "$f" ] || return 1
  read -r c < "$f" 2>/dev/null || c=0
  case "$c" in ''|*[!0-9]*) return 1 ;; esac
  [ "$c" -gt 0 ] || return 1
  c=$((c - 1))
  if [ "$c" -gt 0 ]; then printf '%s\n' "$c" > "$f" 2>/dev/null || true; else rm -f "$f" 2>/dev/null || true; fi
  return 0
}
emit_exit89() {
  if [ -n "${BAKU_RUNTIME_DIR:-}" ] && [ -f "$BAKU_RUNTIME_DIR/cycles-exit89-stderr" ]; then
    cat "$BAKU_RUNTIME_DIR/cycles-exit89-stderr" >&2 2>/dev/null || true
  else
    printf 'scene_open kernels device_init\n' >&2
  fi
}
should_exit89() {
  if [ -z "${BAKU_RUNTIME_DIR:-}" ] || [ ! -d "$BAKU_RUNTIME_DIR" ]; then return 1; fi
  if [ -f "$BAKU_RUNTIME_DIR/cycles-exit89-loop" ]; then return 0; fi
  if take_one "$BAKU_RUNTIME_DIR/cycles-exit89-count"; then return 0; fi
  return 1
}
should_sigkill() {
  if [ -z "${BAKU_RUNTIME_DIR:-}" ] || [ ! -d "$BAKU_RUNTIME_DIR" ]; then return 1; fi
  if take_one "$BAKU_RUNTIME_DIR/cycles-sigkill-count"; then return 0; fi
  return 1
}
check_fail() {
  if [ -n "${BAKU_RUNTIME_DIR:-}" ] && [ -f "$BAKU_RUNTIME_DIR/cycles-fail" ]; then
    printf 'injected cycles worker failure\n' >&2
    return 1
  fi
  return 0
}
apply_delay() {
  d='0.000'
  if [ -n "${BAKU_RUNTIME_DIR:-}" ] && [ -f "$BAKU_RUNTIME_DIR/cycles-delay-s" ]; then
    read -r rd < "$BAKU_RUNTIME_DIR/cycles-delay-s" 2>/dev/null || rd=""
    if [ -n "$rd" ]; then d="$rd"; fi
  fi
  case "$d" in
    ""|0|0.0|0.00|0.000) ;;
    *) sleep "$d" ;;
  esac
}
is_probe_render() {
  if [ -n "${BA_RENDER_INPUT:-}" ] && [ -f "$BA_RENDER_INPUT" ]; then
    sz=$(wc -c < "$BA_RENDER_INPUT" 2>/dev/null || echo 999999)
    case "$sz" in ''|*[!0-9]*) return 1 ;; esac
    if [ "$sz" -le 64 ] 2>/dev/null; then return 0; fi
  fi
  return 1
}
if [ "${1:-}" = "--serve" ] && [ "${2:-}" = "stdio" ]; then
  not_probe=1
  if is_probe_render; then not_probe=0; fi
  if [ "$not_probe" = "1" ]; then inc_count; fi
  record_inv "$@"
  if [ "$not_probe" = "1" ]; then
    if should_exit89; then emit_exit89; exit 89; fi
  fi
  check_fail || exit 1
  fifo="${TMPDIR:-/tmp}/ba-cw-$$.fifo"
  rm -f "$fifo"
  mkfifo "$fifo" || exit 1
  '@REAL@' "$@" < "$fifo" &
  wpid=$!
  trap 'exec 3>&- 2>/dev/null || true; kill -9 "$wpid" 2>/dev/null || true; rm -f "$fifo"' EXIT INT TERM HUP
  exec 3>"$fifo"
  rm -f "$fifo"
  while IFS= read -r line; do
    case "$line" in
      *'"bsg_path"'*)
        record_inv "$@"
        if [ "$not_probe" = "1" ]; then
          if should_exit89; then
            emit_exit89
            kill -9 "$wpid" 2>/dev/null || true
            exec 3>&- 2>/dev/null || true
            rm -f "$fifo"
            trap - EXIT INT TERM HUP
            exit 89
          fi
        fi
        check_fail || { kill -9 "$wpid" 2>/dev/null || true; exit 1; }
        if [ "$not_probe" = "1" ]; then
          if should_sigkill; then
            apply_delay
            kill -9 "$wpid" 2>/dev/null || true
            exec 3>&- 2>/dev/null || true
            rm -f "$fifo"
            trap - EXIT INT TERM HUP
            kill -9 $$
          fi
        fi
        apply_delay
        check_fail || { kill -9 "$wpid" 2>/dev/null || true; exit 1; }
        ;;
    esac
    printf '%s\n' "$line" >&3 || break
  done
  exec 3>&-
  trap - EXIT INT TERM HUP
  wait "$wpid"
  exit $?
fi
inc_count
record_inv "$@"
if should_exit89; then emit_exit89; exit 89; fi
check_fail || exit 1
if should_sigkill; then
  apply_delay
  '@REAL@' "$@" &
  wpid=$!
  ( trap - EXIT INT TERM HUP; sleep 0.08; kill -9 "$wpid" 2>/dev/null || true; sleep 0.02; kill -9 $$ ) &
  kpid=$!
  trap 'kill -9 "$wpid" 2>/dev/null || true; kill -9 "$kpid" 2>/dev/null || true' EXIT INT TERM HUP
  wait "$wpid" 2>/dev/null || true
  kill -9 "$kpid" 2>/dev/null || true
  trap - EXIT INT TERM HUP
  kill -9 $$
fi
apply_delay
check_fail || exit 1
exec '@REAL@' "$@"
"#;

impl FaultCyclesRuntime {
    fn new(real_worker: &Path, tag: &str) -> anyhow::Result<Self> {
        let inner = SlowCyclesRuntime::new(real_worker, 0.0, tag)?;
        let wrapper = inner
            .bins
            .cycles_worker
            .clone()
            .expect("slow runtime has cycles worker");
        let real = fs::canonicalize(real_worker)?;
        let real_q = real.to_string_lossy().replace('\'', "'\\''");
        let script = FAULT_CYCLES_SCRIPT.replace("@REAL@", &real_q);
        fs::write(&wrapper, script)?;
        fs::set_permissions(&wrapper, fs::Permissions::from_mode(0o755))?;
        Ok(Self { inner })
    }

    fn bins(&self) -> Bins {
        self.inner.bins.clone()
    }
}

// ba-core cycles_live retries a dead Cycles worker inside the render child up
// to this many spawn attempts before surfacing a fatal worker failure.
const FAULT_CYCLES_LIVE_RESTART_BUDGET: u64 = 4;

fn fault_file(sb: &Sandbox, name: &str) -> PathBuf {
    sb.runtime_dir.join(name)
}

fn fault_set_exit89_count(sb: &Sandbox, n: u64) {
    let path = fault_file(sb, "cycles-exit89-count");
    if n == 0 {
        let _ = fs::remove_file(path);
    } else {
        fs::write(path, format!("{n}\n")).expect("write cycles-exit89-count");
    }
}

fn fault_set_exit89_loop(sb: &Sandbox, on: bool) {
    let path = fault_file(sb, "cycles-exit89-loop");
    if on {
        fs::write(path, "1\n").expect("enable cycles-exit89-loop");
    } else {
        let _ = fs::remove_file(path);
    }
}

fn fault_set_exit89_stderr(sb: &Sandbox, text: &str) {
    fs::write(fault_file(sb, "cycles-exit89-stderr"), format!("{text}\n"))
        .expect("write cycles-exit89-stderr");
}

fn fault_set_sigkill_count(sb: &Sandbox, n: u64) {
    let path = fault_file(sb, "cycles-sigkill-count");
    if n == 0 {
        let _ = fs::remove_file(path);
    } else {
        fs::write(path, format!("{n}\n")).expect("write cycles-sigkill-count");
    }
}

fn fault_clear_all(sb: &Sandbox) {
    for name in [
        "cycles-delay-s",
        "cycles-fail",
        "cycles-exit89-count",
        "cycles-exit89-loop",
        "cycles-exit89-stderr",
        "cycles-sigkill-count",
        "cycles-count",
        "cycles-invocations",
    ] {
        let _ = fs::remove_file(fault_file(sb, name));
    }
}

fn fault_node_cycles_count(sb: &Sandbox) -> u64 {
    fs::read_to_string(fault_file(sb, "cycles-count"))
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Relay cluster helper (Home + ephemeral workers over real p2p-relay+proxy)
// ---------------------------------------------------------------------------

struct RelayCluster {
    home: FarmNode,
    workers: Vec<FarmNode>,
    worker_ids: Vec<String>,
    invite_ids: Vec<String>,
    joins: Vec<ChildGuard>,
    proxy: TcpThrottleProxy,
    relay: RelayServer,
    rate_per_sec: u32,
    rate_burst: u32,
    max_data_tx: u64,
}

impl RelayCluster {
    fn start(
        prop: &str,
        label: &str,
        bins: Bins,
        relay_bin: &Path,
        ip: &str,
        max_data_tx: u64,
        worker_count: usize,
        shrink_sndbuf: Option<i32>,
    ) -> Self {
        let mut cfg = RelayCfg::new(ip, max_data_tx);
        cfg.shrink_sndbuf = shrink_sndbuf;
        let relay = RelayServer::start(relay_bin, &cfg)
            .unwrap_or_else(|e| panic!("{prop}: start p2p-relay: {e}"));
        // Keep the proxy upstream receive buffer at its default: shrinking it
        // before connect permanently pins the TCP window scale so the relay
        // queue drains too slowly after the throttle is lifted.
        let proxy = TcpThrottleProxy::start(relay.ws_addr(), ip, false)
            .unwrap_or_else(|e| panic!("{prop}: start throttle proxy: {e}"));
        let policy = json!({
            "loopback": false,
            "device": "CPU",
            "mdns": false,
            "relay": true,
            "relay_only": true,
            "relay_url": proxy.url(),
        });
        let mut home = FarmNode::with_policy(
            label,
            "home",
            &policy,
            SandboxOpts {
                bins: Some(bins.clone()),
                timeout: Some(Duration::from_secs(120)),
                ..SandboxOpts::default()
            },
        )
        .unwrap_or_else(|e| panic!("{prop}: create relay home: {e:#}"));
        home.sb.extra_env.push((
            "BAKU_FARM_ASSET_ROOT".to_owned(),
            path_str(&home.sb.work_dir),
        ));
        let first_invite = invite_cloud(&home, "film", 600, prop);
        proxy.wait_accepted(1, Duration::from_secs(30), prop);
        let mut workers = Vec::new();
        let mut worker_ids = Vec::new();
        let mut invite_ids = Vec::new();
        let mut joins = Vec::new();
        for i in 0..worker_count {
            let node = FarmNode::with_policy(
                &format!("{label}-w{i}"),
                "eph",
                &policy,
                SandboxOpts {
                    bins: Some(bins.clone()),
                    timeout: Some(Duration::from_secs(120)),
                    ..SandboxOpts::default()
                },
            )
            .unwrap_or_else(|e| panic!("{prop}: create relay worker {i}: {e:#}"));
            let existing = cloud_worker_ids(&home, prop);
            let (invite_id, token) = if i == 0 {
                first_invite.clone()
            } else {
                invite_cloud(&home, "film", 600, prop)
            };
            let mut join = spawn_ephemeral(&node.sb, &token, &format!("{label}-join-{i}"))
                .unwrap_or_else(|e| panic!("{prop}: spawn ephemeral worker {i}: {e:#}"));
            wait_invite_state(&home, &invite_id, Duration::from_secs(60), prop, |s| {
                s == "idle"
            });
            proxy.wait_accepted(2 + i as u64, Duration::from_secs(30), prop);
            let wid = discover_new_worker_id(&home, &existing, Duration::from_secs(30), prop);
            assert!(
                join.try_wait().is_none(),
                "{prop}: ephemeral join {i} exited early"
            );
            workers.push(node);
            worker_ids.push(wid);
            invite_ids.push(invite_id);
            joins.push(join);
        }
        let expected = worker_ids.clone();
        wait_until(
            Duration::from_secs(60),
            Duration::from_millis(50),
            &format!("{prop}: relay workers idle"),
            || {
                home.status().ok().is_some_and(|st| {
                    expected.iter().all(|wid| {
                        farm_worker(&st, wid).is_some_and(|row| {
                            row["state"].as_str() == Some("idle")
                                && row["leased"].as_array().is_some_and(Vec::is_empty)
                        })
                    })
                })
            },
        )
        .unwrap_or_else(|e| panic!("{prop}: {e:#}\n{}", home.dump_logs()));
        Self {
            home,
            workers,
            worker_ids,
            invite_ids,
            joins,
            proxy,
            relay,
            rate_per_sec: cfg.rate_per_sec,
            rate_burst: cfg.rate_burst,
            max_data_tx: cfg.max_data_tx,
        }
    }

    fn stop_all(&mut self) {
        for w in &self.workers {
            w.sb.stop_all();
        }
        self.home.sb.stop_all();
        for join in &mut self.joins {
            join.kill_group();
        }
    }
}

impl Drop for RelayCluster {
    fn drop(&mut self) {
        for w in &self.workers {
            w.sb.stop_all();
        }
        self.home.sb.stop_all();
        for join in &mut self.joins {
            join.kill_group();
        }
    }
}

fn build_packed_blend_bytes(
    label: &str,
    prop: &str,
    texture_dim: u32,
    last_frame: u32,
    min_bytes: u64,
) -> Vec<u8> {
    let sb = Sandbox::new(&format!("p06-packed-{label}"))
        .unwrap_or_else(|e| panic!("{prop}: packed sandbox: {e:#}"));
    let assets = sb.work_dir.join("assets");
    fs::create_dir_all(&assets).expect("create packed assets dir");
    write_noise_png(
        &assets.join("noise.png"),
        texture_dim,
        texture_dim,
        0x51ee_d0d1 ^ u64::from(last_frame),
        [120, 90, 200],
    )
    .expect("write packed noise png");
    let script = format!(
        r#"use baku;

pub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{
    s.render_engine("CYCLES")?
    s.frame_range(0i32, {last_frame}i32)?
    s.sky(0.05, 0.06, 0.07)?
    let mat = s.material("NoiseMat", baku.pbr(0.9, 0.9, 0.9, 0.0, 0.4))?.albedo_map("noise.png")?
    let b = s.box("NoiseCube", 1.2, 1.2, 1.2)?.at(0.0, 0.0, 0.6)?.mat(mat)?
    let _ = b.key_loc(0u32, -1.1, 0.0, 0.6)?
    let _ = b.key_loc({last_frame}u32, 1.1, 0.0, 0.6)?
    let _ = s.light(baku.point(1100.0, 0.2).at(2.0, -3.0, 3.0))?
    s.shot(baku.Shot {{ frame: 0u32, name: "Cam", camera: baku.camera(42.0).at(0.0, -4.8, 1.8).look_at(0.0, 0.0, 0.6) }})?
    s.save_blend_ex("packed.blend", baku.SaveBlendOptions {{ relative_remap: true, autopack: true, compress: false, copy: false }})?
}}
"#
    );
    let script_path = assets.join("packed.blood");
    fs::write(&script_path, script).expect("write packed blood scene");
    let mut cmd = sb.ba_cmd();
    cmd.current_dir(&assets)
        .arg("run")
        .arg(&script_path)
        .args(["--session", "packed_author", "--no-qa"]);
    let out = run_command(cmd, None, Duration::from_secs(180))
        .unwrap_or_else(|e| panic!("{prop}: run packed scene: {e:#}"));
    out.assert_ok(prop);
    let packed_path = assets.join("packed.blend");
    let bytes = fs::read(&packed_path)
        .unwrap_or_else(|e| panic!("{prop}: read packed.blend: {e:#}"));
    assert!(
        bytes.len() as u64 >= min_bytes,
        "{prop}: packed.blend too small ({} bytes < {min_bytes})",
        bytes.len()
    );
    bytes
}

#[cfg(target_os = "linux")]
fn try_worker_local_row(node: &FarmNode, wid: &str) -> Option<Value> {
    let status = node.status().ok()?;
    let rows = status.pointer("/farm/workers")?.as_array()?;
    rows.iter()
        .find(|row| row["id"].as_str() == Some(wid))
        .or_else(|| rows.first())
        .cloned()
}

fn try_home_worker_row(home: &FarmNode, wid: &str) -> Option<Value> {
    let status = home.status().ok()?;
    farm_worker(&status, wid).cloned()
}

fn cloud_worker_ids(home: &FarmNode, prop: &str) -> BTreeSet<String> {
    let status = home
        .status()
        .unwrap_or_else(|e| panic!("{prop}: home status while listing cloud workers: {e:#}"));
    status
        .pointer("/farm/workers")
        .and_then(Value::as_array)
        .map(|rows| {
            rows.iter()
                .filter_map(|row| {
                    let role = row["role"].as_str().unwrap_or("");
                    let id = row["id"].as_str()?;
                    (role == "cloud"
                        && id.len() == 64
                        && id.bytes().all(|b| b.is_ascii_hexdigit()))
                    .then(|| id.to_owned())
                })
                .collect()
        })
        .unwrap_or_default()
}

fn discover_new_worker_id(
    home: &FarmNode,
    existing: &BTreeSet<String>,
    timeout: Duration,
    prop: &str,
) -> String {
    wait_until_some(
        timeout,
        Duration::from_millis(50),
        &format!("{prop}: new ephemeral cloud worker appears in home status"),
        || {
            let st = home.status().ok()?;
            let rows = st.pointer("/farm/workers")?.as_array()?;
            rows.iter().find_map(|row| {
                let role = row["role"].as_str()?;
                let id = row["id"].as_str()?;
                if role != "cloud"
                    || existing.contains(id)
                    || id.len() != 64
                    || !id.bytes().all(|b| b.is_ascii_hexdigit())
                {
                    return None;
                }
                Some(id.to_owned())
            })
        },
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}\n{}", home.dump_logs()))
}

#[cfg(target_os = "linux")]
fn has_nonempty_srflx(row: &Value) -> bool {
    row["srflx"]
        .as_str()
        .is_some_and(|s| !s.is_empty() && s.contains(':'))
}

// ---------------------------------------------------------------------------
// Scenario A: relay -> direct live upgrade + ICE restart
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
#[test]
fn p_bb_26_06_relay_to_direct_upgrade_and_ice_restart() {
    let prop = "P-BB-26-06-A";
    let Some(real_cycles) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let Some(relay_bin) = Bins::locate()
        .expect("locate bins")
        .require_p2p_relay(prop)
    else {
        return;
    };
    let _ = real_cycles;
    let ip = lan_ipv4();
    let gate = UdpGateSo::new("p06-a").unwrap_or_else(|e| panic!("{prop}: {e}"));
    let relay = RelayServer::start(&relay_bin, &RelayCfg::new(&ip, 458_752))
        .unwrap_or_else(|e| panic!("{prop}: start p2p-relay: {e}"));
    let policy = json!({
        "loopback": false,
        "device": "CPU",
        "mdns": false,
        "relay": true,
        "relay_only": false,
        "relay_url": relay.ws_url(),
        "stun_addr": relay.stun_addr(),
    });
    let extra_env = gate.preload_env(relay.turn_port());
    let opts = SandboxOpts {
        extra_env,
        timeout: Some(Duration::from_secs(120)),
        ..SandboxOpts::default()
    };
    let home = FarmNode::with_policy("t26-p06-a", "home", &policy, opts.clone())
        .unwrap_or_else(|e| panic!("{prop}: create relay home: {e:#}"));
    let worker = FarmNode::with_policy("t26-p06-a", "w0", &policy, opts)
        .unwrap_or_else(|e| panic!("{prop}: create relay worker: {e:#}"));
    let wid = worker
        .id()
        .unwrap_or_else(|e| panic!("{prop}: worker id: {e:#}"));
    let host_out = host_ticket(&home, "film", &wid);
    host_out.assert_ok(prop);
    let ticket = host_out.stdout.trim().to_owned();
    assert!(!ticket.is_empty(), "{prop}: empty host ticket");
    let joined = join_stdin(&worker, &ticket);
    joined.assert_ok(prop);
    wait_worker_idle_empty(&home, &wid, BOOT_WAIT, prop);
    install_scene(&home.sb, "film", prop, ANIM_CUBE_BLOOD);
    let frames_all: Vec<i32> = vec![0, 1, 2, 3];
    let oracle = local_oracle_scene(ANIM_CUBE_BLOOD, &frames_all, RENDER_W, RENDER_H, prop);

    // Establish the real direct path first, then arm the rootless UDP gate so
    // direct probes fail and the live session fails over to the relay path.
    wait_until_some(
        Duration::from_secs(90),
        Duration::from_millis(100),
        &format!("{prop}: initial direct path before gate"),
        || {
            let hst = home.status().ok()?;
            let hr = farm_worker(&hst, &wid)?.clone();
            let wr = try_worker_local_row(&worker, &wid)?;
            (hr["path"] == json!("direct")
                && wr["path"] == json!("direct")
                && matches!(
                    wr["path_detail"].as_str(),
                    Some("direct-lan" | "direct-v4")
                ))
            .then_some(())
        },
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}\n{}", home.dump_logs()));
    gate.enable();

    // Wait until both sides report the relay path with real STUN srflx and it
    // stays stable after the direct failure failover.
    let mut stable = 0u32;
    wait_until_some(
        Duration::from_secs(90),
        Duration::from_millis(100),
        &format!("{prop}: worker settles on relay with srflx"),
        || {
            let hst = home.status().ok()?;
            let hr = farm_worker(&hst, &wid)?.clone();
            let wr = try_worker_local_row(&worker, &wid)?;
            let ok = hr["path"] == json!("relay")
                && hr["path_detail"] == json!("relay")
                && wr["path"] == json!("relay")
                && wr["path_detail"] == json!("relay")
                && has_nonempty_srflx(&hr)
                && has_nonempty_srflx(&wr);
            if ok {
                stable += 1;
            } else {
                stable = 0;
            }
            (stable >= 12).then_some((hr, wr))
        },
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}\n{}", home.dump_logs()));
    let home_row = home_worker_row(&home, &wid, prop);
    let worker_row = worker_local_row(&worker, &wid, prop);
    assert_worker_row_keys(&home_row, prop);
    assert_worker_row_keys(&worker_row, prop);
    assert_eq!(home_row["path"], json!("relay"), "{prop}: {home_row}");
    assert_eq!(
        home_row["path_detail"],
        json!("relay"),
        "{prop}: {home_row}"
    );
    assert_eq!(
        worker_row["path"],
        json!("relay"),
        "{prop}: {worker_row}"
    );
    assert_eq!(
        worker_row["path_detail"],
        json!("relay"),
        "{prop}: {worker_row}"
    );
    assert!(
        has_nonempty_srflx(&home_row),
        "{prop}: Home row missing STUN srflx: {home_row}"
    );
    assert!(
        has_nonempty_srflx(&worker_row),
        "{prop}: worker row missing STUN srflx: {worker_row}"
    );
    let broker_before = broker_pids_sorted(&worker, "--farm-worker", prop);

    // Render one pinned frame over the relay path.
    let relay_out = home.sb.path("a-relay-out");
    let relay_res = run_ba_json_cmd(
        &home.sb,
        "film",
        "render.sequence",
        &sequence_params(&relay_out, &[0], RENDER_W, RENDER_H, Some(&wid)),
        &[],
        Duration::from_secs(120),
        prop,
    );
    let relay_json = ok_json(&relay_res, prop);
    assert_eq!(
        relay_json["frames_rendered"].as_u64(),
        Some(1),
        "{prop}: relay frame: {relay_json}"
    );
    verify_frame_dir(&relay_out, &[0], RENDER_W, RENDER_H, prop);
    verify_oracle_parity(
        &relay_out,
        oracle.path(),
        &[0],
        RENDER_W,
        RENDER_H,
        prop,
    );
    wait_worker_idle_empty(&home, &wid, Duration::from_secs(30), prop);
    assert_broker_unchanged(&worker, "--farm-worker", &broker_before, prop);
    let home_after_relay = home_worker_row(&home, &wid, prop);
    let worker_after_relay = worker_local_row(&worker, &wid, prop);
    let relay_bytes = worker_after_relay["bytes_tx_relay"].as_u64().unwrap_or(0)
        + worker_after_relay["bytes_rx_relay"].as_u64().unwrap_or(0)
        + home_after_relay["bytes_tx_relay"].as_u64().unwrap_or(0)
        + home_after_relay["bytes_rx_relay"].as_u64().unwrap_or(0);
    assert!(
        relay_bytes > 0,
        "{prop}: render over relay moved zero relay bytes: worker={worker_after_relay} home={home_after_relay}"
    );
    let initial_gen = worker_after_relay["ice_gen"].as_u64().unwrap_or(0);
    let initial_restarts = worker_after_relay["ice_restarts"].as_u64().unwrap_or(0);
    assert_eq!(
        worker_after_relay["path"],
        json!("relay"),
        "{prop}: path drifted before gate removal: {worker_after_relay}"
    );

    // Hold the UDP gate until the live relay-only initiator fires a real
    // NeedIceRestart (advancing ice_restarts and ice_gen while still relayed),
    // then remove the gate so the restarted ICE generation upgrades to direct.
    wait_until_some(
        Duration::from_secs(60),
        Duration::from_millis(100),
        &format!("{prop}: live relayed worker triggers ICE restart while UDP gated"),
        || {
            let hst = home.status().ok()?;
            let hr = farm_worker(&hst, &wid)?.clone();
            let wr = try_worker_local_row(&worker, &wid)?;
            let ok = hr["path"] == json!("relay")
                && hr["ice_restarts"].as_u64().unwrap_or(0) >= 1
                && hr["ice_gen"].as_u64().unwrap_or(0) > initial_gen
                && wr["path"] == json!("relay")
                && wr["ice_restarts"].as_u64().unwrap_or(0) >= 1
                && wr["ice_gen"].as_u64().unwrap_or(0) > initial_gen;
            ok.then_some(())
        },
    )
    .unwrap_or_else(|e| {
        panic!(
            "{prop}: {e:#} (initial ice_gen={initial_gen}, initial restarts={initial_restarts})\nworker={:?}\nhome_logs={}",
            try_worker_local_row(&worker, &wid),
            home.dump_logs()
        )
    });
    gate.disable();
    let upgrade = wait_until_some(
        Duration::from_secs(120),
        Duration::from_millis(100),
        &format!("{prop}: live worker upgrades relay -> direct via ICE restart"),
        || {
            let hst = home.status().ok()?;
            let hr = farm_worker(&hst, &wid)?.clone();
            let wr = try_worker_local_row(&worker, &wid)?;
            let direct_detail = matches!(
                wr["path_detail"].as_str(),
                Some("direct-lan" | "direct-v4")
            );
            let ok = hr["path"] == json!("direct")
                && matches!(
                    hr["path_detail"].as_str(),
                    Some("direct-lan" | "direct-v4")
                )
                && wr["path"] == json!("direct")
                && direct_detail
                && wr["direct_upgrades"].as_u64().unwrap_or(0) >= 1
                && wr["ice_restarts"].as_u64().unwrap_or(0) >= 1
                && wr["ice_gen"].as_u64().unwrap_or(0) > initial_gen;
            ok.then_some((hr, wr))
        },
    )
    .unwrap_or_else(|e| {
        panic!(
            "{prop}: {e:#} (initial ice_gen={initial_gen}, initial restarts={initial_restarts})\nworker={:?}\nhome_logs={}",
            try_worker_local_row(&worker, &wid),
            home.dump_logs()
        )
    });
    let _ = upgrade;
    assert_broker_unchanged(&worker, "--farm-worker", &broker_before, prop);
    let home_direct = home_worker_row(&home, &wid, prop);
    let worker_direct = worker_local_row(&worker, &wid, prop);
    assert_worker_row_keys(&home_direct, prop);
    assert_worker_row_keys(&worker_direct, prop);
    assert_eq!(home_direct["path"], json!("direct"), "{prop}: {home_direct}");
    assert_eq!(worker_direct["path"], json!("direct"), "{prop}: {worker_direct}");
    assert!(
        matches!(
            home_direct["path_detail"].as_str(),
            Some("direct-lan" | "direct-v4")
        ),
        "{prop}: Home path_detail: {home_direct}"
    );
    assert!(
        matches!(
            worker_direct["path_detail"].as_str(),
            Some("direct-lan" | "direct-v4")
        ),
        "{prop}: worker path_detail: {worker_direct}"
    );
    assert!(
        home_direct["direct_upgrades"].as_u64().unwrap_or(0) >= 1,
        "{prop}: Home direct_upgrades: {home_direct}"
    );
    assert!(
        home_direct["ice_restarts"].as_u64().unwrap_or(0) >= 1,
        "{prop}: Home ice_restarts: {home_direct}"
    );
    assert!(
        home_direct["ice_gen"].as_u64().unwrap_or(0) > initial_gen,
        "{prop}: Home ice_gen did not advance above {initial_gen}: {home_direct}"
    );
    assert!(
        worker_direct["direct_upgrades"].as_u64().unwrap_or(0) >= 1,
        "{prop}: worker direct_upgrades: {worker_direct}"
    );
    assert!(
        worker_direct["ice_restarts"].as_u64().unwrap_or(0) >= 1,
        "{prop}: worker ice_restarts: {worker_direct}"
    );
    assert!(
        worker_direct["ice_gen"].as_u64().unwrap_or(0) > initial_gen,
        "{prop}: ice_gen did not advance above {initial_gen}: {worker_direct}"
    );

    // Render across/after the transition and verify direct bytes + exact oracle.
    let direct_out = home.sb.path("a-direct-out");
    let direct_res = run_ba_json_cmd(
        &home.sb,
        "film",
        "render.sequence",
        &sequence_params(&direct_out, &[1, 2, 3], RENDER_W, RENDER_H, Some(&wid)),
        &[],
        Duration::from_secs(120),
        prop,
    );
    let direct_json = ok_json(&direct_res, prop);
    assert_eq_frames(&direct_json, 3, prop, "direct frames");
    verify_frame_dir(&direct_out, &[1, 2, 3], RENDER_W, RENDER_H, prop);
    verify_oracle_parity(
        &direct_out,
        oracle.path(),
        &[1, 2, 3],
        RENDER_W,
        RENDER_H,
        prop,
    );
    wait_worker_idle_empty(&home, &wid, Duration::from_secs(30), prop);
    assert_broker_unchanged(&worker, "--farm-worker", &broker_before, prop);
    let home_after_direct = home_worker_row(&home, &wid, prop);
    let worker_after_direct = worker_local_row(&worker, &wid, prop);
    let direct_tx = worker_after_direct["bytes_tx_direct"].as_u64().unwrap_or(0)
        + home_after_direct["bytes_tx_direct"].as_u64().unwrap_or(0);
    assert!(
        direct_tx > 0,
        "{prop}: no direct bytes after upgrade: worker={worker_after_direct} home={home_after_direct}"
    );
    assert_eq!(
        worker_after_direct["path"],
        json!("direct"),
        "{prop}: {worker_after_direct}"
    );
    assert_no_render_children(&worker, Duration::from_secs(20), prop);
    assert_no_render_children(&home, Duration::from_secs(20), prop);
    let worker_sb = &worker.sb;
    let home_sb = &home.sb;
    worker_sb.stop_all();
    home_sb.stop_all();
    assert_no_sandbox_procs(worker_sb, Duration::from_secs(20), prop);
    assert_no_sandbox_procs(home_sb, Duration::from_secs(20), prop);
    drop(relay);
    gate.disable();
}

// ---------------------------------------------------------------------------
// Scenario B: real relay backpressure on bulk fan-out + cwnd adaptation
// ---------------------------------------------------------------------------

#[test]
fn p_bb_26_06_relay_backpressure_bulk_fanout() {
    let prop = "P-BB-26-06-B";
    let Some(real_cycles) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let Some(relay_bin) = Bins::locate()
        .expect("locate bins")
        .require_p2p_relay(prop)
    else {
        return;
    };
    let mut bins = Bins::locate().expect("locate bins").clone();
    if bins.cycles_worker.is_none() {
        bins.cycles_worker = Some(real_cycles);
    }
    let ip = lan_ipv4();
    let frames: Vec<i32> = (0..8).collect();
    let width = 96u32;
    let height = 96u32;
    // Multi-MB packed texture (still >= 6 MiB): keeps the throttled staging
    // phase below the farm worker's 9 s link-offer timeout while exercising
    // real relay backpressure on bulk fan-out.
    let packed_bytes = build_packed_blend_bytes(
        "b1",
        prop,
        1280,
        PACKED_SCENE_LAST,
        6 * 1024 * 1024,
    );
    let oracle = local_oracle_blend_bytes(&packed_bytes, &frames, width, height, prop);

    let mut cluster = RelayCluster::start(
        prop,
        "t26-p06-b1",
        bins.clone(),
        &relay_bin,
        &ip,
        262_144,
        3,
        Some(8192),
    );
    let blend_path = cluster.home.sb.work_dir.join("assets/packed.blend");
    fs::create_dir_all(blend_path.parent().unwrap()).expect("create B assets dir");
    fs::write(&blend_path, &packed_bytes).expect("write B packed.blend");
    open_blend(&cluster.home.sb, "film", prop, &blend_path);

    for (idx, wid) in cluster.worker_ids.iter().enumerate() {
        wait_until_some(
            Duration::from_secs(60),
            Duration::from_millis(50),
            &format!("{prop}: worker {idx} negotiated relay limits"),
            || {
                let wr = try_home_worker_row(&cluster.home, wid)?;
                let lim = wr.get("relay_limits")?;
                (wr["path"] == json!("relay")
                    && wr["path_detail"] == json!("relay")
                    && lim["max_tx_buf_bytes"].as_u64() == Some(262_144)
                    && wr["relay_max_cwnd_bytes"].as_u64().unwrap_or(0) > 0)
                    .then_some(())
            },
        )
        .unwrap_or_else(|e| {
            panic!(
                "{prop}: {e:#}; row={:?}\n{}",
                cluster
                    .worker_ids
                    .iter()
                    .enumerate()
                    .map(|(i, wid)| (i, try_home_worker_row(&cluster.home, wid)))
                    .collect::<Vec<_>>(),
                cluster.home.dump_logs()
            )
        });
    }
    cluster.proxy.set_down_rate_bps(16_384);
    let out_dir = cluster.home.sb.path("b1-out");
    let payload = sequence_params(&out_dir, &frames, width, height, None).to_string();
    let invite_arg = cluster.invite_ids.join(",");
    let mut cmd = cluster.home.sb.ba_cmd();
    cmd.args([
        "--session",
        "film",
        "render.sequence",
        "--json",
        payload.as_str(),
        "--cloud-only",
        "--invite",
        invite_arg.as_str(),
    ]);
    let mut child = ChildGuard::spawn(cmd, &cluster.home.sb.logs_dir, "p06-b1-render")
        .expect("spawn B1 render");

    wait_until_some(
        Duration::from_secs(30),
        Duration::from_millis(10),
        &format!("{prop}: proxy sees real relay 0x02 PAUSE frame"),
        || cluster.proxy.bp_pause_seen().then_some(()),
    )
    .unwrap_or_else(|e| {
        let early = child.try_wait();
        let st = cluster.home.status().ok();
        let rows: Vec<Option<Value>> = cluster
            .worker_ids
            .iter()
            .map(|wid| try_home_worker_row(&cluster.home, wid))
            .collect();
        let jobs = st
            .as_ref()
            .and_then(|s| s.pointer("/farm/jobs"))
            .cloned();
        panic!(
            "{prop}: {e:#}; early={early:?} stats={:?} accepted={} rows={rows:?} jobs={jobs:?} frames={} stdout={} stderr={} relay_log={}",
            cluster.relay.stats(),
            cluster.proxy.accepted(),
            committed_png_count(&out_dir),
            child.stdout_text(),
            child.stderr_text(),
            cluster.relay.log_text()
        )
    });
    let pause_stats = cluster.relay.stats();
    assert_eq!(
        pause_stats.dropped_data_tx, 0,
        "{prop}: relay dropped data before pause: {pause_stats:?}"
    );
    cluster.proxy.set_down_rate_bps(0);
    cluster.proxy.set_worker_rcvbuf(1_048_576);
    cluster.relay.release_small_sndbuf();
    let resume_stats = wait_until_some(
        Duration::from_secs(30),
        Duration::from_millis(20),
        &format!("{prop}: relay emits real 0x02 PAUSE and RESUME backpressure"),
        || {
            let st = cluster.relay.stats();
            (st.bp_pause > 0 && st.bp_resume > 0).then_some(st)
        },
    )
    .unwrap_or_else(|e| {
        let early = child.try_wait();
        panic!(
            "{prop}: {e:#}; early={early:?} accepted={} stats={:?} frames={} stdout={} stderr={} relay_log={}",
            cluster.proxy.accepted(),
            cluster.relay.stats(),
            committed_png_count(&out_dir),
            child.stdout_text(),
            child.stderr_text(),
            cluster.relay.log_text()
        )
    });
    assert!(
        cluster.proxy.bp_resume_seen(),
        "{prop}: proxy never saw relay 0x02 RESUME frame: {resume_stats:?}"
    );
    assert_eq!(
        resume_stats.dropped_data_tx, 0,
        "{prop}: relay dropped data during backpressure: {resume_stats:?}"
    );
    assert_eq!(
        resume_stats.bp_drop, 0,
        "{prop}: relay dropped a frame under backpressure: {resume_stats:?}"
    );

    let timeout = Duration::from_secs(150);
    let started = Instant::now();
    let mut observed_status: Option<Value> = None;
    let mut observed_job: Option<Value> = None;
    let status = wait_until_some(
        timeout,
        Duration::from_millis(50),
        &format!("{prop}: backpressure fanout render exit"),
        || {
            if let Ok(st) = cluster.home.status() {
                if let Some(rows) = st.pointer("/farm/workers").and_then(Value::as_array)
                    && cluster
                        .worker_ids
                        .iter()
                        .all(|wid| rows.iter().any(|r| r["id"].as_str() == Some(wid)))
                {
                    observed_status = Some(st.clone());
                }
                if let Some(job) = st
                    .pointer("/farm/jobs")
                    .and_then(Value::as_array)
                    .and_then(|jobs| {
                        jobs.iter()
                            .find(|j| {
                                j["session"] == json!("film")
                                    && j["total"].as_u64() == Some(frames.len() as u64)
                                    && j["stage"] == json!("complete")
                            })
                            .cloned()
                    })
                {
                    if observed_status.is_none() {
                        observed_status = Some(st);
                    }
                    observed_job = Some(job);
                }
            }
            if started.elapsed() > timeout {
                return None;
            }
            child.try_wait()
        },
    )
    .unwrap_or_else(|e| {
        panic!(
            "{prop}: {e:#}; stdout={} stderr={} relay_log={}",
            child.stdout_text(),
            child.stderr_text(),
            cluster.relay.log_text()
        )
    });
    let stdout = child.stdout_text();
    let stderr = child.stderr_text();
    if !status.success() {
        let st = cluster.home.status().ok();
        let rows: Vec<Option<Value>> = cluster
            .worker_ids
            .iter()
            .map(|wid| try_home_worker_row(&cluster.home, wid))
            .collect();
        let jobs = st.as_ref().and_then(|s| s.pointer("/farm/jobs")).cloned();
        panic!(
            "{prop}: fanout render failed ({status:?}) elapsed={:?}\nstdout:\n{stdout}\nstderr:\n{stderr}\nrows={rows:?}\njobs={jobs:?}\nrelay_log={}\n{}",
            started.elapsed(),
            cluster.relay.log_text(),
            cluster.home.dump_logs()
        );
    }
    let result = parse_child_result(&stdout, prop);
    assert_eq_frames(&result, frames.len(), prop, "B1 render");
    verify_frame_dir(&out_dir, &frames, width, height, prop);
    verify_oracle_parity(&out_dir, oracle.path(), &frames, width, height, prop);

    if let Ok(st) = cluster.home.status()
        && st
            .pointer("/farm/workers")
            .and_then(Value::as_array)
            .is_some_and(|rows| {
                cluster
                    .worker_ids
                    .iter()
                    .all(|wid| rows.iter().any(|r| r["id"].as_str() == Some(wid)))
            })
        && st
            .pointer("/farm/jobs")
            .and_then(Value::as_array)
            .is_some_and(|jobs| {
                jobs.iter().any(|j| {
                    j["session"] == json!("film")
                        && j["total"].as_u64() == Some(frames.len() as u64)
                        && j["stage"] == json!("complete")
                })
            })
    {
        if let Some(job) = st
            .pointer("/farm/jobs")
            .and_then(Value::as_array)
            .and_then(|jobs| {
                jobs.iter()
                    .find(|j| {
                        j["session"] == json!("film")
                            && j["total"].as_u64() == Some(frames.len() as u64)
                            && j["stage"] == json!("complete")
                    })
                    .cloned()
            })
        {
            observed_job = Some(job);
        }
        observed_status = Some(st);
    }
    let final_status = observed_status.unwrap_or_else(|| {
        cluster
            .home
            .status()
            .unwrap_or_else(|e| panic!("{prop}: home status after B1: {e:#}"))
    });
    let job = observed_job.unwrap_or_else(|| {
        panic!(
            "{prop}: never observed complete B1 job row in home status\n{}",
            cluster.home.dump_logs()
        )
    });
    assert_eq!(job["stage"], json!("complete"), "{prop}: {job}");
    assert_eq!(job["verified"].as_u64(), Some(frames.len() as u64), "{prop}: {job}");
    assert_eq!(job["home_frames"].as_u64(), Some(0), "{prop}: {job}");
    assert_eq!(job["stale_rejections"].as_u64(), Some(0), "{prop}: {job}");
    assert_eq!(job["retries"].as_u64(), Some(0), "{prop}: {job}");
    verify_partition(&job, frames.len() as u64, prop);

    let final_relay = cluster.relay.stats();
    assert!(
        final_relay.bp_pause > 0 && final_relay.bp_resume > 0,
        "{prop}: final relay stats missing pause/resume: {final_relay:?}"
    );
    assert_eq!(
        final_relay.dropped_data_tx, 0,
        "{prop}: relay dropped data: {final_relay:?}"
    );
    assert_eq!(
        final_relay.bp_drop, 0,
        "{prop}: relay bp_drop nonzero: {final_relay:?}"
    );

    let mut home_pauses = 0u64;
    let mut home_resumes = 0u64;
    let mut home_drops = 0u64;
    for row in final_status
        .pointer("/farm/workers")
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("{prop}: final status lacks /farm/workers: {final_status}"))
    {
        home_pauses += row["relay_bp_pauses"].as_u64().unwrap_or(0);
        home_resumes += row["relay_bp_resumes"].as_u64().unwrap_or(0);
        home_drops += row["relay_bp_drops"].as_u64().unwrap_or(0);
    }
    assert!(
        home_pauses > 0 && home_resumes > 0,
        "{prop}: Home rows did not observe 0x02 relay_bp pause/resume: pauses={home_pauses} resumes={home_resumes} status={final_status}"
    );
    assert_eq!(
        home_drops, 0,
        "{prop}: Home rows observed relay_bp drops: {final_status}"
    );

    let mut round1_max_cwnd = 0u64;
    for (idx, wid) in cluster.worker_ids.iter().enumerate() {
        let home_row = farm_worker(&final_status, wid)
            .cloned()
            .unwrap_or_else(|| panic!("{prop}: final status missing worker {wid}: {final_status}"));
        assert_worker_row_keys(&home_row, prop);
        assert_eq!(home_row["path"], json!("relay"), "{prop}: {home_row}");
        assert_eq!(home_row["path_detail"], json!("relay"), "{prop}: {home_row}");
        assert_eq!(home_row["bytes_tx_direct"].as_u64(), Some(0), "{prop}: {home_row}");
        assert!(
            home_row["bytes_tx_relay"].as_u64().unwrap_or(0) > 0,
            "{prop}: Home sent zero relay bytes to worker {idx}: {home_row}"
        );
        assert_eq!(home_row["relay_bp_drops"].as_u64(), Some(0), "{prop}: {home_row}");
        assert_eq!(home_row["relay_paused"].as_bool(), Some(false), "{prop}: {home_row}");
        relay_limits_matches(
            &home_row,
            cluster.max_data_tx,
            cluster.rate_per_sec,
            cluster.rate_burst,
            prop,
        );
        let cwnd = home_row["relay_max_cwnd_bytes"].as_u64().unwrap_or(0);
        assert!(cwnd > 0, "{prop}: worker {idx} relay_max_cwnd_bytes: {home_row}");
        round1_max_cwnd = round1_max_cwnd.max(cwnd);
        assert_eq!(home_row["state"], json!("idle"), "{prop}: {home_row}");
        assert!(
            home_row["leased"].as_array().is_some_and(Vec::is_empty),
            "{prop}: {home_row}"
        );
    }
    for worker in &cluster.workers {
        assert_no_render_children(worker, Duration::from_secs(20), prop);
    }
    assert_no_render_children(&cluster.home, Duration::from_secs(20), prop);
    cluster.stop_all();
    drop(cluster);

    // Round 2: relay advertises a larger 448 KiB buffer; clients must learn the
    // new limits and scale relay_max_cwnd_bytes automatically, rendering cleanly.
    let frames2: Vec<i32> = (0..6).collect();
    let mut cluster2 = RelayCluster::start(
        prop,
        "t26-p06-b2",
        bins,
        &relay_bin,
        &ip,
        458_752,
        3,
        None,
    );
    let blend2 = cluster2.home.sb.work_dir.join("assets/packed.blend");
    fs::create_dir_all(blend2.parent().unwrap()).expect("create B2 assets dir");
    fs::write(&blend2, &packed_bytes).expect("write B2 packed.blend");
    open_blend(&cluster2.home.sb, "film", prop, &blend2);
    for (idx, wid) in cluster2.worker_ids.iter().enumerate() {
        wait_until_some(
            Duration::from_secs(60),
            Duration::from_millis(50),
            &format!("{prop}: B2 worker {idx} negotiates 448KiB limits"),
            || {
                let wr = try_home_worker_row(&cluster2.home, wid)?;
                let lim = wr.get("relay_limits")?;
                (wr["path"] == json!("relay")
                    && lim["max_tx_buf_bytes"].as_u64() == Some(458_752))
                    .then_some(())
            },
        )
        .unwrap_or_else(|e| panic!("{prop}: {e:#}\n{}", cluster2.home.dump_logs()));
    }
    let out_dir2 = cluster2.home.sb.path("b2-out");
    let payload2 = sequence_params(&out_dir2, &frames2, width, height, None).to_string();
    let invite_arg2 = cluster2.invite_ids.join(",");
    let mut cmd2 = cluster2.home.sb.ba_cmd();
    cmd2.args([
        "--session",
        "film",
        "render.sequence",
        "--json",
        payload2.as_str(),
        "--cloud-only",
        "--invite",
        invite_arg2.as_str(),
    ]);
    let mut child2 = ChildGuard::spawn(cmd2, &cluster2.home.sb.logs_dir, "p06-b2-render")
        .expect("spawn B2 render");
    let started2 = Instant::now();
    let timeout2 = Duration::from_secs(150);
    let mut observed_status2: Option<Value> = None;
    let mut observed_job2: Option<Value> = None;
    let status2 = wait_until_some(
        timeout2,
        Duration::from_millis(50),
        &format!("{prop}: B2 render exit"),
        || {
            if let Ok(st) = cluster2.home.status()
                && let Some(rows) = st.pointer("/farm/workers").and_then(Value::as_array)
                && cluster2
                    .worker_ids
                    .iter()
                    .all(|wid| rows.iter().any(|r| r["id"].as_str() == Some(wid)))
            {
                if let Some(job) = st
                    .pointer("/farm/jobs")
                    .and_then(Value::as_array)
                    .and_then(|jobs| {
                        jobs.iter()
                            .find(|j| {
                                j["session"] == json!("film")
                                    && j["total"].as_u64() == Some(frames2.len() as u64)
                                    && j["stage"] == json!("complete")
                            })
                            .cloned()
                    })
                {
                    observed_job2 = Some(job);
                }
                observed_status2 = Some(st);
            }
            if started2.elapsed() > timeout2 {
                return None;
            }
            child2.try_wait()
        },
    )
    .unwrap_or_else(|e| {
        panic!(
            "{prop}: {e:#}; stdout={} stderr={} relay_log={}",
            child2.stdout_text(),
            child2.stderr_text(),
            cluster2.relay.log_text()
        )
    });
    let stdout2 = child2.stdout_text();
    let stderr2 = child2.stderr_text();
    assert!(
        status2.success(),
        "{prop}: B2 render failed ({status2:?})\nstdout:\n{stdout2}\nstderr:\n{stderr2}"
    );
    let result2 = parse_child_result(&stdout2, prop);
    assert_eq_frames(&result2, frames2.len(), prop, "B2 render");
    verify_frame_dir(&out_dir2, &frames2, width, height, prop);
    verify_oracle_parity(&out_dir2, oracle.path(), &frames2, width, height, prop);
    let _ = observed_status2;
    let status2_final = wait_until_some(
        Duration::from_secs(15),
        Duration::from_millis(50),
        &format!("{prop}: B2 post-exit complete job and idle workers"),
        || {
            let st = cluster2.home.status().ok()?;
            if let Some(job) = st
                .pointer("/farm/jobs")
                .and_then(Value::as_array)
                .and_then(|jobs| {
                    jobs.iter()
                        .find(|j| {
                            j["session"] == json!("film")
                                && j["total"].as_u64() == Some(frames2.len() as u64)
                                && j["stage"] == json!("complete")
                        })
                        .cloned()
                })
            {
                observed_job2 = Some(job);
            }
            observed_job2.as_ref()?;
            let rows = st.pointer("/farm/workers")?.as_array()?;
            let all_idle = cluster2.worker_ids.iter().all(|wid| {
                rows.iter().any(|r| {
                    r["id"].as_str() == Some(wid)
                        && r["state"] == json!("idle")
                        && r["leased"].as_array().is_some_and(Vec::is_empty)
                })
            });
            all_idle.then_some(st)
        },
    )
    .unwrap_or_else(|e| {
        panic!(
            "{prop}: {e:#}; last_status={:?}\n{}",
            cluster2.home.status().ok(),
            cluster2.home.dump_logs()
        )
    });
    let job2 = observed_job2.unwrap_or_else(|| {
        panic!(
            "{prop}: never observed complete B2 job row\n{}",
            cluster2.home.dump_logs()
        )
    });
    assert_eq!(job2["stage"], json!("complete"), "{prop}: {job2}");
    assert_eq!(job2["verified"].as_u64(), Some(frames2.len() as u64), "{prop}: {job2}");
    assert_eq!(job2["home_frames"].as_u64(), Some(0), "{prop}: {job2}");
    assert_eq!(job2["stale_rejections"].as_u64(), Some(0), "{prop}: {job2}");
    verify_partition(&job2, frames2.len() as u64, prop);
    let mut round2_max_cwnd = 0u64;
    for (idx, wid) in cluster2.worker_ids.iter().enumerate() {
        let home_row = farm_worker(&status2_final, wid)
            .cloned()
            .unwrap_or_else(|| panic!("{prop}: B2 status missing worker {wid}: {status2_final}"));
        assert_worker_row_keys(&home_row, prop);
        assert_eq!(home_row["path"], json!("relay"), "{prop}: {home_row}");
        assert_eq!(home_row["bytes_tx_direct"].as_u64(), Some(0), "{prop}: {home_row}");
        assert!(
            home_row["bytes_tx_relay"].as_u64().unwrap_or(0) > 0,
            "{prop}: B2 Home sent zero relay bytes: {home_row}"
        );
        relay_limits_matches(
            &home_row,
            cluster2.max_data_tx,
            cluster2.rate_per_sec,
            cluster2.rate_burst,
            prop,
        );
        let cwnd2 = home_row["relay_max_cwnd_bytes"].as_u64().unwrap_or(0);
        assert!(cwnd2 > 0, "{prop}: B2 worker {idx} relay_max_cwnd_bytes: {home_row}");
        round2_max_cwnd = round2_max_cwnd.max(cwnd2);
        assert_eq!(home_row["state"], json!("idle"), "{prop}: {home_row}");
        assert!(
            home_row["leased"].as_array().is_some_and(Vec::is_empty),
            "{prop}: {home_row}"
        );
    }
    assert!(
        round2_max_cwnd > round1_max_cwnd && round2_max_cwnd > 262_144,
        "{prop}: relay_max_cwnd_bytes did not adapt: round1={round1_max_cwnd} round2={round2_max_cwnd}"
    );
    let stats2 = cluster2.relay.stats();
    assert_eq!(stats2.dropped_data_tx, 0, "{prop}: B2 drops: {stats2:?}");
    assert_eq!(stats2.bp_drop, 0, "{prop}: B2 bp_drop: {stats2:?}");
    for worker in &cluster2.workers {
        assert_no_render_children(worker, Duration::from_secs(20), prop);
    }
    assert_no_render_children(&cluster2.home, Duration::from_secs(20), prop);
    cluster2.stop_all();
}

// ---------------------------------------------------------------------------
// Scenario C: straggler work stealing + staging rebalance + no overwrite
// ---------------------------------------------------------------------------

struct InvitedWorker {
    node: FarmNode,
    wid: String,
    invite_id: String,
    join: ChildGuard,
}

fn spawn_invited_worker(
    prop: &str,
    home: &FarmNode,
    bins: &Bins,
    label: &str,
    tag: &str,
) -> InvitedWorker {
    let node = FarmNode::with_policy(
        label,
        "eph",
        &json!({"loopback": true, "device": "CPU"}),
        SandboxOpts {
            bins: Some(bins.clone()),
            timeout: Some(Duration::from_secs(120)),
            ..SandboxOpts::default()
        },
    )
    .unwrap_or_else(|e| panic!("{prop}: create invited worker {label}: {e:#}"));
    let existing = cloud_worker_ids(home, prop);
    let (invite_id, token) = invite_cloud(home, "film", 600, prop);
    let join = spawn_ephemeral(&node.sb, &token, tag)
        .unwrap_or_else(|e| panic!("{prop}: spawn invited worker {tag}: {e:#}"));
    wait_invite_state(home, &invite_id, Duration::from_secs(60), prop, |s| {
        s == "idle"
    });
    let wid = discover_new_worker_id(home, &existing, Duration::from_secs(30), prop);
    wait_worker_idle_empty(home, &wid, Duration::from_secs(30), prop);
    InvitedWorker {
        node,
        wid,
        invite_id,
        join,
    }
}

fn stop_invited_workers(workers: &mut [InvitedWorker]) {
    for w in workers.iter() {
        w.node.sb.stop_all();
    }
    for w in workers.iter_mut() {
        w.join.kill_group();
    }
}

#[test]
fn p_bb_26_06_straggler_work_stealing_and_staging_rebalance() {
    let prop = "P-BB-26-06-C";
    let Some(real_cycles) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let slow = SlowCyclesRuntime::new(&real_cycles, 0.0, "p06-c")
        .unwrap_or_else(|e| panic!("{prop}: slow cycles runtime: {e:#}"));
    let home_cluster = FarmCluster::with_config(
        "t26-p06-c",
        0,
        json!({"loopback": true, "device": "CPU"}),
        Some(slow.bins.clone()),
    )
    .unwrap_or_else(|e| panic!("{prop}: create home: {e:#}"));
    let home = &home_cluster.home;
    install_scene(&home.sb, "film", prop, ANIM_CUBE_BLOOD);
    let frames: Vec<i32> = (0..16).collect();
    let oracle = local_oracle_scene(ANIM_CUBE_BLOOD, &frames, RENDER_W, RENDER_H, prop);

    let mut workers = Vec::new();
    for i in 0..4 {
        let w = spawn_invited_worker(
            prop,
            home,
            &slow.bins,
            &format!("t26-p06-c-w{i}"),
            &format!("c-join-{i}"),
        );
        workers.push(w);
    }
    // W0 is fast; W1..W3 are slow but alive (heartbeats continue during sleep).
    set_node_cycles_delay(&workers[0].node.sb, 0.0);
    for w in &workers[1..] {
        set_node_cycles_delay(&w.node.sb, 15.0);
    }
    let invite_arg = workers
        .iter()
        .map(|w| w.invite_id.as_str())
        .collect::<Vec<_>>()
        .join(",");
    let w0_id = workers[0].wid.clone();
    let out_dir = home.sb.path("c1-out");
    let payload = sequence_params(&out_dir, &frames, RENDER_W, RENDER_H, None).to_string();
    let mut cmd = home.sb.ba_cmd();
    cmd.args([
        "--session",
        "film",
        "render.sequence",
        "--json",
        payload.as_str(),
        "--cloud-only",
        "--invite",
        invite_arg.as_str(),
    ]);
    let mut child =
        ChildGuard::spawn(cmd, &home.sb.logs_dir, "p06-c1-render").expect("spawn C1 render");
    let started = Instant::now();
    let timeout = Duration::from_secs(70);
    let mut observed_job: Option<Value> = None;
    let status = wait_until_some(
        timeout,
        Duration::from_millis(50),
        &format!("{prop}: straggler-stealing render exit"),
        || {
            if let Ok(st) = home.status()
                && let Some(job) = st
                    .pointer("/farm/jobs")
                    .and_then(Value::as_array)
                    .and_then(|jobs| {
                        jobs.iter()
                            .find(|j| {
                                j["session"] == json!("film")
                                    && j["total"].as_u64() == Some(frames.len() as u64)
                                    && j["stage"] == json!("complete")
                            })
                            .cloned()
                    })
            {
                observed_job = Some(job);
            }
            child.try_wait()
        },
    )
    .unwrap_or_else(|e| {
        panic!(
            "{prop}: {e:#}; stdout={} stderr={}",
            child.stdout_text(),
            child.stderr_text()
        )
    });
    let elapsed = started.elapsed();
    let stdout = child.stdout_text();
    let stderr = child.stderr_text();
    assert!(
        status.success(),
        "{prop}: straggler render failed ({status:?})\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    let result = parse_child_result(&stdout, prop);
    assert_eq_frames(&result, frames.len(), prop, "C1 render");
    assert!(
        elapsed < Duration::from_secs(30),
        "{prop}: straggler render took {elapsed:?} (expected well under slow siblings' 60s)"
    );
    let job = observed_job.or_else(|| {
        home.status().ok().and_then(|st| {
            st.pointer("/farm/jobs")
                .and_then(Value::as_array)
                .and_then(|jobs| {
                    jobs.iter()
                        .find(|j| {
                            j["session"] == json!("film")
                                && j["total"].as_u64() == Some(frames.len() as u64)
                                && j["stage"] == json!("complete")
                        })
                        .cloned()
                })
        })
    }).unwrap_or_else(|| panic!("{prop}: never observed complete C1 job\n{}", home.dump_logs()));
    assert_eq!(job["verified"].as_u64(), Some(frames.len() as u64), "{prop}: {job}");
    assert_eq!(job["home_frames"].as_u64(), Some(0), "{prop}: {job}");
    assert_eq!(job["retries"].as_u64(), Some(0), "{prop}: {job}");
    assert_eq!(job["stale_rejections"].as_u64(), Some(0), "{prop}: {job}");
    assert!(job.get("stolen_frames").is_some(), "{prop}: missing stolen_frames: {job}");
    assert!(
        job.get("speculative_leases").is_some(),
        "{prop}: missing speculative_leases: {job}"
    );
    assert!(
        job.get("hedged_in_flight").is_some(),
        "{prop}: missing hedged_in_flight: {job}"
    );
    let steals = job["stolen_frames"].as_u64().unwrap_or(0)
        + job["speculative_leases"].as_u64().unwrap_or(0);
    assert!(
        steals > 0,
        "{prop}: expected benign-superseded work stealing/hedging > 0: {job}"
    );
    verify_partition(&job, frames.len() as u64, prop);
    let w0_verified = lane_verified(&job, &w0_id);
    assert!(
        w0_verified >= (frames.len() as u64 * 3) / 4,
        "{prop}: fast W0 did not finish the vast majority ({w0_verified}/{}): {job}",
        frames.len()
    );
    verify_frame_dir(&out_dir, &frames, RENDER_W, RENDER_H, prop);
    verify_oracle_parity(&out_dir, oracle.path(), &frames, RENDER_W, RENDER_H, prop);
    let before_settle = snapshot_valid_pngs(&out_dir, RENDER_W, RENDER_H, prop);
    assert_eq!(before_settle.len(), frames.len(), "{prop}: snapshot frame count");

    // Let slow siblings complete late; their commits must not overwrite verified PNGs.
    for w in &workers {
        set_node_cycles_delay(&w.node.sb, 0.0);
    }
    for w in &workers {
        wait_worker_idle_empty(home, &w.wid, Duration::from_secs(45), prop);
    }
    let after_settle = snapshot_valid_pngs(&out_dir, RENDER_W, RENDER_H, prop);
    assert_eq!(
        after_settle, before_settle,
        "{prop}: late slow-sibling completion overwrote verified PNGs"
    );
    for w in &workers {
        assert_no_render_children(&w.node, Duration::from_secs(20), prop);
        assert_no_sandbox_zombies(&w.node.sb, Duration::from_secs(5), prop);
    }
    stop_invited_workers(&mut workers);
    drop(workers);

    // ---- Staging-stalled sibling subcase: W0 is pre-warmed; W2's bulk scene
    // staging is throttled to a tiny trickle so it stays alive in staging while
    // W0 steals its staging lease and completes the sequence.
    let Some(relay_bin) = Bins::locate()
        .expect("locate bins")
        .require_p2p_relay(prop)
    else {
        return;
    };
    let ip = lan_ipv4();
    let packed_bytes = build_packed_blend_bytes("c-stage", prop, 1024, 5, 2 * 1024 * 1024);
    let stage_w = 64u32;
    let stage_h = 64u32;
    let stage_frames: Vec<i32> = vec![1, 2, 3, 4, 5];
    let stage_oracle = local_oracle_blend_bytes(
        &packed_bytes,
        &[0, 1, 2, 3, 4, 5],
        stage_w,
        stage_h,
        prop,
    );
    let mut relay_cluster = RelayCluster::start(
        prop,
        "t26-p06-cstage",
        slow.bins.clone(),
        &relay_bin,
        &ip,
        458_752,
        2,
        None,
    );
    let blend_path = relay_cluster.home.sb.work_dir.join("assets/packed.blend");
    fs::create_dir_all(blend_path.parent().unwrap()).expect("create C staging assets dir");
    fs::write(&blend_path, &packed_bytes).expect("write C staging packed.blend");
    open_blend(&relay_cluster.home.sb, "film", prop, &blend_path);
    let invite0 = relay_cluster.invite_ids[0].clone();
    let invite2 = relay_cluster.invite_ids[1].clone();
    let wid0 = relay_cluster.worker_ids[0].clone();
    let wid2 = relay_cluster.worker_ids[1].clone();
    for wid in [&wid0, &wid2] {
        wait_until_some(
            Duration::from_secs(60),
            Duration::from_millis(50),
            &format!("{prop}: staging worker on relay"),
            || {
                let wr = try_home_worker_row(&relay_cluster.home, wid)?;
                (wr["path"] == json!("relay")).then_some(())
            },
        )
        .unwrap_or_else(|e| panic!("{prop}: {e:#}\n{}", relay_cluster.home.dump_logs()));
    }
    // Pre-warm only W0 with frame 0 so its scene cache and warm render child exist.
    let pre_out = relay_cluster.home.sb.path("c-stage-prewarm");
    let pre_res = run_ba_json_cmd(
        &relay_cluster.home.sb,
        "film",
        "render.sequence",
        &json!({
            "out_dir": path_str(&pre_out),
            "frames": [0],
            "width": stage_w,
            "height": stage_h,
            "samples": 1u32,
            "engine": "CYCLES",
            "device": "CPU",
        }),
        &["--cloud-only", "--invite", invite0.as_str()],
        Duration::from_secs(120),
        prop,
    );
    let pre_json = ok_json(&pre_res, prop);
    assert_eq_frames(&pre_json, 1, prop, "C staging prewarm");
    verify_frame_dir(&pre_out, &[0], stage_w, stage_h, prop);
    verify_oracle_parity(&pre_out, stage_oracle.path(), &[0], stage_w, stage_h, prop);
    wait_worker_idle_empty(&relay_cluster.home, &wid0, Duration::from_secs(30), prop);
    wait_worker_idle_empty(&relay_cluster.home, &wid2, Duration::from_secs(30), prop);
    let broker_w0 = broker_pids_sorted(&relay_cluster.workers[0], "--farm-worker", prop);
    let broker_w2 = broker_pids_sorted(&relay_cluster.workers[1], "--farm-worker", prop);

    // Throttle every relay->peer downstream to 16 KiB/s. W2's multi-MB scene
    // staging stalls while pings/pongs and W0's cached work trickle through.
    relay_cluster.proxy.set_down_rate_bps(16_384);
    let stage_out = relay_cluster.home.sb.path("c-stage-out");
    let stage_invites = format!("{invite0},{invite2}");
    let stage_payload = sequence_params(&stage_out, &stage_frames, stage_w, stage_h, None).to_string();
    let mut stage_cmd = relay_cluster.home.sb.ba_cmd();
    stage_cmd.args([
        "--session",
        "film",
        "render.sequence",
        "--json",
        stage_payload.as_str(),
        "--cloud-only",
        "--invite",
        stage_invites.as_str(),
    ]);
    let mut stage_child = ChildGuard::spawn(
        stage_cmd,
        &relay_cluster.home.sb.logs_dir,
        "p06-c-stage-render",
    )
    .expect("spawn C staging render");
    let stage_started = Instant::now();
    let stage_timeout = Duration::from_secs(90);
    let mut stage_job: Option<Value> = None;
    let mut saw_w2_staging = false;
    let mut observed_w2_states: BTreeSet<String> = BTreeSet::new();
    let stage_status = wait_until_some(
        stage_timeout,
        Duration::from_millis(50),
        &format!("{prop}: staging-stalled render exit"),
        || {
            if let Ok(st) = relay_cluster.home.status() {
                if let Some(w2) = farm_worker(&st, &wid2) {
                    let state = w2["state"].as_str().unwrap_or("");
                    observed_w2_states.insert(state.to_owned());
                    // W2 must stay connected/alive while its bulk staging lags.
                    if state == "staging" {
                        saw_w2_staging = true;
                    }
                }
                if let Some(job) = st
                    .pointer("/farm/jobs")
                    .and_then(Value::as_array)
                    .and_then(|jobs| {
                        jobs.iter()
                            .find(|j| {
                                j["session"] == json!("film")
                                    && j["total"].as_u64() == Some(stage_frames.len() as u64)
                                    && j["stage"] == json!("complete")
                            })
                            .cloned()
                    })
                {
                    stage_job = Some(job);
                }
            }
            if stage_started.elapsed() > stage_timeout {
                return None;
            }
            stage_child.try_wait()
        },
    )
    .unwrap_or_else(|e| {
        panic!(
            "{prop}: {e:#}; stdout={} stderr={} home_logs={}",
            stage_child.stdout_text(),
            stage_child.stderr_text(),
            relay_cluster.home.dump_logs()
        )
    });
    let stage_stdout = stage_child.stdout_text();
    let stage_stderr = stage_child.stderr_text();
    assert!(
        stage_status.success(),
        "{prop}: staging render failed ({stage_status:?})\nstdout:\n{stage_stdout}\nstderr:\n{stage_stderr}"
    );
    let stage_result = parse_child_result(&stage_stdout, prop);
    assert_eq_frames(&stage_result, stage_frames.len(), prop, "C staging render");
    if stage_job.is_none()
        && let Ok(st) = relay_cluster.home.status()
    {
        stage_job = st
            .pointer("/farm/jobs")
            .and_then(Value::as_array)
            .and_then(|jobs| {
                jobs.iter()
                    .find(|j| {
                        j["session"] == json!("film")
                            && j["total"].as_u64() == Some(stage_frames.len() as u64)
                            && j["stage"] == json!("complete")
                    })
                    .cloned()
            });
    }
    let job2 = stage_job.unwrap_or_else(|| {
        panic!("{prop}: never observed complete staging job\n{}", relay_cluster.home.dump_logs())
    });
    assert_eq!(job2["verified"].as_u64(), Some(stage_frames.len() as u64), "{prop}: {job2}");
    assert_eq!(job2["home_frames"].as_u64(), Some(0), "{prop}: {job2}");
    assert_eq!(job2["retries"].as_u64(), Some(0), "{prop}: {job2}");
    assert_eq!(job2["stale_rejections"].as_u64(), Some(0), "{prop}: {job2}");
    assert!(
        job2.get("stolen_frames").is_some() && job2.get("speculative_leases").is_some(),
        "{prop}: missing staging steal counters: {job2}"
    );
    assert!(
        job2["stolen_frames"].as_u64().unwrap_or(0) > 0,
        "{prop}: staging-stalled sibling had no stolen_frames: {job2}"
    );
    assert!(
        saw_w2_staging,
        "{prop}: throttled W2 was never observed in staging state (states={observed_w2_states:?}, job={job2})"
    );
    verify_partition(&job2, stage_frames.len() as u64, prop);
    assert!(
        lane_verified(&job2, &wid0) >= (stage_frames.len() as u64 * 2) / 3,
        "{prop}: warm W0 did not complete staged sequence: {job2}"
    );
    verify_frame_dir(&stage_out, &stage_frames, stage_w, stage_h, prop);
    verify_oracle_parity(
        &stage_out,
        stage_oracle.path(),
        &stage_frames,
        stage_w,
        stage_h,
        prop,
    );
    let stage_before = snapshot_valid_pngs(&stage_out, stage_w, stage_h, prop);

    // Release the throttle so the late staging attempt drains and releases its lease.
    relay_cluster.proxy.set_down_rate_bps(0);
    wait_worker_idle_empty(&relay_cluster.home, &wid0, Duration::from_secs(60), prop);
    wait_worker_idle_empty(&relay_cluster.home, &wid2, Duration::from_secs(60), prop);
    assert_broker_unchanged(&relay_cluster.workers[0], "--farm-worker", &broker_w0, prop);
    assert_broker_unchanged(&relay_cluster.workers[1], "--farm-worker", &broker_w2, prop);
    let stage_after = snapshot_valid_pngs(&stage_out, stage_w, stage_h, prop);
    assert_eq!(
        stage_after, stage_before,
        "{prop}: late staging sibling overwrote verified PNGs"
    );
    for w in &relay_cluster.workers {
        assert_no_render_children(w, Duration::from_secs(20), prop);
    }
    assert_no_render_children(&relay_cluster.home, Duration::from_secs(20), prop);
    relay_cluster.stop_all();
}

// ---------------------------------------------------------------------------
// Scenario D: Cycles worker exit 89 + SIGKILL crash + bounded failure contracts
// ---------------------------------------------------------------------------

fn assert_cycles_render_failed_envelope(out: &CmdOut, prop: &str) {
    let value = err_envelope_code(out, prop, "INVALID_STATE", 5);
    assert_eq!(
        value.pointer("/error/details/reason").and_then(Value::as_str),
        Some("worker_render_failed"),
        "{prop}: {value}"
    );
    assert_eq!(
        value
            .pointer("/error/details/error_code")
            .and_then(Value::as_str),
        Some("cycles_render_failed"),
        "{prop}: {value}"
    );
}

fn assert_no_png_written(dir: &Path, prop: &str) {
    for name in dir_entries(dir) {
        assert!(
            !name.starts_with('.') || !name.ends_with(".png"),
            "{prop}: unexpected hidden PNG {name}"
        );
        if name.ends_with(".png") && !name.starts_with('.') {
            panic!("{prop}: worker_render_failed wrote PNG {name} in {}", dir.display());
        }
    }
}

#[test]
fn p_bb_26_06_cycles_crash_89_and_oom_resilience() {
    let prop = "P-BB-26-06-D";
    let Some(real_cycles) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let fault = FaultCyclesRuntime::new(&real_cycles, "p06-d")
        .unwrap_or_else(|e| panic!("{prop}: fault cycles runtime: {e:#}"));
    let fault_bins = fault.bins();
    let frames: Vec<i32> = (0..8).collect();
    let oracle = local_oracle_scene(ANIM_CUBE_BLOOD, &frames, RENDER_W, RENDER_H, prop);

    // Subcase 1/2: two ephemeral workers; W1 fails, healthy W2 must finish all frames.
    let home_cluster = FarmCluster::with_config(
        "t26-p06-d",
        0,
        json!({"loopback": true, "device": "CPU"}),
        Some(fault_bins.clone()),
    )
    .unwrap_or_else(|e| panic!("{prop}: create D home: {e:#}"));
    let home = &home_cluster.home;
    install_scene(&home.sb, "film", prop, ANIM_CUBE_BLOOD);
    let w1 = spawn_invited_worker(prop, home, &fault_bins, "t26-p06-d-w1", "d-join-1");
    let w2 = spawn_invited_worker(prop, home, &fault_bins, "t26-p06-d-w2", "d-join-2");
    let invite_arg = format!("{},{}", w1.invite_id, w2.invite_id);

    // (1a-single) W1 exits 89 once with misleading stderr; the render child's
    // inner Cycles restart recovers the single transient failure and the job
    // finishes with oracle parity.
    fault_clear_all(&w1.node.sb);
    fault_set_exit89_count(&w1.node.sb, 1);
    fault_set_exit89_stderr(&w1.node.sb, "scene_open kernels device_init");
    let out_single = home.sb.path("d-exit89-once-out");
    let payload_single =
        sequence_params(&out_single, &frames, RENDER_W, RENDER_H, None).to_string();
    let mut cmd_single = home.sb.ba_cmd();
    cmd_single.args([
        "--session",
        "film",
        "render.sequence",
        "--json",
        payload_single.as_str(),
        "--cloud-only",
        "--invite",
        invite_arg.as_str(),
    ]);
    let out_single_cmd = run_command(cmd_single, None, Duration::from_secs(90))
        .unwrap_or_else(|e| panic!("{prop}: spawn exit89-once render: {e:#}"));
    let res_single = ok_json(&out_single_cmd, prop);
    assert_eq_frames(&res_single, frames.len(), prop, "exit89-once render");
    verify_frame_dir(&out_single, &frames, RENDER_W, RENDER_H, prop);
    verify_oracle_parity(&out_single, oracle.path(), &frames, RENDER_W, RENDER_H, prop);
    let job_single = wait_farm_job(
        home,
        Duration::from_secs(20),
        "exit89-once job complete",
        prop,
        |j| {
            j["session"] == json!("film")
                && j["total"].as_u64() == Some(frames.len() as u64)
                && j["stage"] == json!("complete")
                && j["verified"].as_u64() == Some(frames.len() as u64)
        },
    );
    assert_eq!(job_single["stage"], json!("complete"), "{prop}: {job_single}");
    assert_eq!(job_single["retries"].as_u64(), Some(0), "{prop}: {job_single}");
    assert_eq!(
        job_single["stale_rejections"].as_u64(),
        Some(0),
        "{prop}: {job_single}"
    );
    let w1_single = lane_verified(&job_single, &w1.wid);
    let w2_single = lane_verified(&job_single, &w2.wid);
    assert!(
        w1_single > 0 && w2_single > 0,
        "{prop}: single exit89 did not recover both lanes: {job_single}"
    );
    assert_eq!(
        w1_single + w2_single,
        frames.len() as u64,
        "{prop}: single exit89 lane partition mismatch: {job_single}"
    );
    verify_partition(&job_single, frames.len() as u64, prop);
    assert_eq!(
        fault_node_cycles_count(&w1.node.sb),
        w1_single + 1,
        "{prop}: single exit89 must be consumed once and restarted in place"
    );
    wait_worker_idle_empty(home, &w1.wid, Duration::from_secs(30), prop);
    wait_worker_idle_empty(home, &w2.wid, Duration::from_secs(30), prop);
    assert_no_render_children(&w1.node, Duration::from_secs(20), prop);
    assert_no_render_children(&w2.node, Duration::from_secs(20), prop);
    assert_no_sandbox_zombies(&w1.node.sb, Duration::from_secs(5), prop);
    assert_no_sandbox_zombies(&w2.node.sb, Duration::from_secs(5), prop);

    // (1a) W1 exits 89 for every inner restart attempt with misleading stderr,
    // exhausting the render child's bounded restart budget; W2 completes cleanly.
    fault_clear_all(&w1.node.sb);
    fault_set_exit89_count(&w1.node.sb, FAULT_CYCLES_LIVE_RESTART_BUDGET);
    fault_set_exit89_stderr(&w1.node.sb, "scene_open kernels device_init");
    let out_a = home.sb.path("d-exit89-count-out");
    let payload_a = sequence_params(&out_a, &frames, RENDER_W, RENDER_H, None).to_string();
    let mut cmd_a = home.sb.ba_cmd();
    cmd_a.args([
        "--session",
        "film",
        "render.sequence",
        "--json",
        payload_a.as_str(),
        "--cloud-only",
        "--invite",
        invite_arg.as_str(),
    ]);
    let out = run_command(cmd_a, None, Duration::from_secs(90))
        .unwrap_or_else(|e| panic!("{prop}: spawn exit89-count render: {e:#}"));
    let res = ok_json(&out, prop);
    assert_eq_frames(&res, frames.len(), prop, "exit89-count render");
    verify_frame_dir(&out_a, &frames, RENDER_W, RENDER_H, prop);
    verify_oracle_parity(&out_a, oracle.path(), &frames, RENDER_W, RENDER_H, prop);
    let job_a = wait_farm_job(
        home,
        Duration::from_secs(20),
        "exit89-count job complete",
        prop,
        |j| {
            j["session"] == json!("film")
                && j["total"].as_u64() == Some(frames.len() as u64)
                && j["stage"] == json!("complete")
                && j["verified"].as_u64() == Some(frames.len() as u64)
        },
    );
    assert_eq!(
        lane_verified(&job_a, &w2.wid),
        frames.len() as u64,
        "{prop}: healthy W2 did not verify all frames after W1 exit89: {job_a}"
    );
    assert_eq!(
        lane_verified(&job_a, &w1.wid),
        0,
        "{prop}: failed W1 verified frames: {job_a}"
    );
    verify_partition(&job_a, frames.len() as u64, prop);
    assert_eq!(
        fault_node_cycles_count(&w1.node.sb),
        FAULT_CYCLES_LIVE_RESTART_BUDGET,
        "{prop}: W1 exit89-count must exhaust the bounded inner restart budget once, not be retried in a loop"
    );
    wait_worker_idle_empty(home, &w1.wid, Duration::from_secs(30), prop);
    wait_worker_idle_empty(home, &w2.wid, Duration::from_secs(30), prop);
    assert_no_render_children(&w1.node, Duration::from_secs(20), prop);
    assert_no_render_children(&w2.node, Duration::from_secs(20), prop);
    assert_no_sandbox_zombies(&w1.node.sb, Duration::from_secs(5), prop);
    assert_no_sandbox_zombies(&w2.node.sb, Duration::from_secs(5), prop);

    // (1b) W1 exit 89 loop; must be declined once, W2 still finishes all frames.
    fault_clear_all(&w1.node.sb);
    fault_set_exit89_loop(&w1.node.sb, true);
    fault_set_exit89_stderr(&w1.node.sb, "scene_open kernels device_init");
    let out_b = home.sb.path("d-exit89-loop-out");
    let payload_b = sequence_params(&out_b, &frames, RENDER_W, RENDER_H, None).to_string();
    let mut cmd_b = home.sb.ba_cmd();
    cmd_b.args([
        "--session",
        "film",
        "render.sequence",
        "--json",
        payload_b.as_str(),
        "--cloud-only",
        "--invite",
        invite_arg.as_str(),
    ]);
    let out_b_cmd = run_command(cmd_b, None, Duration::from_secs(90))
        .unwrap_or_else(|e| panic!("{prop}: spawn exit89-loop render: {e:#}"));
    let res_b = ok_json(&out_b_cmd, prop);
    assert_eq_frames(&res_b, frames.len(), prop, "exit89-loop render");
    verify_frame_dir(&out_b, &frames, RENDER_W, RENDER_H, prop);
    verify_oracle_parity(&out_b, oracle.path(), &frames, RENDER_W, RENDER_H, prop);
    let job_b = wait_farm_job(
        home,
        Duration::from_secs(20),
        "exit89-loop job complete",
        prop,
        |j| {
            j["session"] == json!("film")
                && j["total"].as_u64() == Some(frames.len() as u64)
                && j["stage"] == json!("complete")
                && j["verified"].as_u64() == Some(frames.len() as u64)
        },
    );
    assert_eq!(
        lane_verified(&job_b, &w2.wid),
        frames.len() as u64,
        "{prop}: healthy W2 did not verify all frames after W1 exit89-loop: {job_b}"
    );
    assert_eq!(
        lane_verified(&job_b, &w1.wid),
        0,
        "{prop}: W1 exit89-loop verified frames: {job_b}"
    );
    verify_partition(&job_b, frames.len() as u64, prop);
    assert_eq!(
        fault_node_cycles_count(&w1.node.sb),
        FAULT_CYCLES_LIVE_RESTART_BUDGET,
        "{prop}: W1 exit89-loop must be declined once after the bounded inner restart budget, not retried repeatedly"
    );
    wait_worker_idle_empty(home, &w1.wid, Duration::from_secs(30), prop);
    wait_worker_idle_empty(home, &w2.wid, Duration::from_secs(30), prop);
    assert_no_render_children(&w1.node, Duration::from_secs(20), prop);
    assert_no_render_children(&w2.node, Duration::from_secs(20), prop);
    assert_no_sandbox_zombies(&w1.node.sb, Duration::from_secs(5), prop);
    assert_no_sandbox_zombies(&w2.node.sb, Duration::from_secs(5), prop);

    // (2) W1 inner cycles worker SIGKILL mid-frame; unpinned restarts/recovers,
    // broker PIDs stay identical and every frame reaches oracle parity.
    fault_clear_all(&w1.node.sb);
    fault_clear_all(&w2.node.sb);
    fault_set_sigkill_count(&w1.node.sb, 1);
    let broker_w1_before = broker_pids_sorted(&w1.node, "--farm-worker", prop);
    let broker_w2_before = broker_pids_sorted(&w2.node, "--farm-worker", prop);
    let out_c = home.sb.path("d-sigkill-out");
    let payload_c = sequence_params(&out_c, &frames, RENDER_W, RENDER_H, None).to_string();
    let mut cmd_c = home.sb.ba_cmd();
    cmd_c.args([
        "--session",
        "film",
        "render.sequence",
        "--json",
        payload_c.as_str(),
        "--cloud-only",
        "--invite",
        invite_arg.as_str(),
    ]);
    let out_c_cmd = run_command(cmd_c, None, Duration::from_secs(90))
        .unwrap_or_else(|e| panic!("{prop}: spawn sigkill render: {e:#}"));
    let res_c = ok_json(&out_c_cmd, prop);
    assert_eq_frames(&res_c, frames.len(), prop, "sigkill recovery render");
    verify_frame_dir(&out_c, &frames, RENDER_W, RENDER_H, prop);
    verify_oracle_parity(&out_c, oracle.path(), &frames, RENDER_W, RENDER_H, prop);
    let job_c = wait_farm_job(
        home,
        Duration::from_secs(20),
        "sigkill recovery job complete",
        prop,
        |j| {
            j["session"] == json!("film")
                && j["total"].as_u64() == Some(frames.len() as u64)
                && j["stage"] == json!("complete")
                && j["verified"].as_u64() == Some(frames.len() as u64)
        },
    );
    verify_partition(&job_c, frames.len() as u64, prop);
    assert!(
        lane_verified(&job_c, &w1.wid) > 0 || lane_verified(&job_c, &w2.wid) > 0,
        "{prop}: SIGKILL recovery completed with no verified frames: {job_c}"
    );
    assert!(
        !fault_file(&w1.node.sb, "cycles-sigkill-count").exists(),
        "{prop}: W1 sigkill fault was not consumed"
    );
    assert!(
        fault_node_cycles_count(&w1.node.sb) >= 1,
        "{prop}: W1 was never invoked for SIGKILL test"
    );
    assert_broker_unchanged(&w1.node, "--farm-worker", &broker_w1_before, prop);
    assert_broker_unchanged(&w2.node, "--farm-worker", &broker_w2_before, prop);
    wait_worker_idle_empty(home, &w1.wid, Duration::from_secs(30), prop);
    wait_worker_idle_empty(home, &w2.wid, Duration::from_secs(30), prop);
    assert_no_render_children(&w1.node, Duration::from_secs(20), prop);
    assert_no_render_children(&w2.node, Duration::from_secs(20), prop);
    assert_no_sandbox_zombies(&w1.node.sb, Duration::from_secs(5), prop);
    assert_no_sandbox_zombies(&w2.node.sb, Duration::from_secs(5), prop);
    let mut dw = [w1, w2];
    stop_invited_workers(&mut dw);
    drop(dw);
    drop(home_cluster);

    // (3) All workers fail with exit 89: pinned and cloud-only both return
    // INVALID_STATE / worker_render_failed / cycles_render_failed.
    let cluster3 = FarmCluster::with_config(
        "t26-p06-d3",
        2,
        json!({"loopback": true, "device": "CPU"}),
        Some(fault_bins.clone()),
    )
    .unwrap_or_else(|e| panic!("{prop}: create D3 cluster: {e:#}"));
    cluster3
        .pair_all("film", Duration::from_secs(90))
        .unwrap_or_else(|e| panic!("{prop}: pair D3 workers: {e:#}\n{}", cluster3.home.dump_logs()));
    install_scene(&cluster3.home.sb, "film", prop, ANIM_CUBE_BLOOD);
    let home3 = &cluster3.home;
    let wid1 = cluster3.worker_ids[0].clone();
    let wid2 = cluster3.worker_ids[1].clone();
    let node1 = &cluster3.workers[0];
    let node2 = &cluster3.workers[1];
    fault_clear_all(&node1.sb);
    fault_clear_all(&node2.sb);
    fault_set_exit89_loop(&node1.sb, true);
    fault_set_exit89_stderr(&node1.sb, "scene_open kernels device_init");
    let pin_frames: Vec<i32> = vec![0, 1, 2, 3];
    let pin_fail_dir = home3.sb.path("d-pinned-fail-out");
    let pin_fail_params = sequence_params(
        &pin_fail_dir,
        &pin_frames,
        RENDER_W,
        RENDER_H,
        Some(&wid1),
    );
    let pin_started = Instant::now();
    let pin_fail_out = run_ba_json_cmd(
        &home3.sb,
        "film",
        "render.sequence",
        &pin_fail_params,
        &[],
        Duration::from_secs(60),
        prop,
    );
    assert_cycles_render_failed_envelope(&pin_fail_out, prop);
    assert!(
        pin_started.elapsed() < Duration::from_secs(30),
        "{prop}: pinned all-fail did not fail bounded ({:?})",
        pin_started.elapsed()
    );
    assert_no_png_written(&pin_fail_dir, prop);
    assert_eq!(
        fault_node_cycles_count(&node1.sb),
        FAULT_CYCLES_LIVE_RESTART_BUDGET,
        "{prop}: pinned loop worker must be declined once after the bounded inner restart budget, not retried in a loop"
    );
    wait_worker_idle_empty(home3, &wid1, Duration::from_secs(30), prop);
    wait_worker_idle_empty(home3, &wid2, Duration::from_secs(30), prop);
    assert_no_render_children(node1, Duration::from_secs(20), prop);
    assert_no_render_children(home3, Duration::from_secs(20), prop);
    assert_no_sandbox_zombies(&node1.sb, Duration::from_secs(5), prop);
    assert!(
        home3.status().ok().is_some_and(|st| {
            st.pointer("/farm/jobs")
                .and_then(Value::as_array)
                .is_none_or(|jobs| jobs.iter().all(|j| j["stage"] != json!("render")))
        }),
        "{prop}: pinned all-fail left a hung job: {}",
        home3.dump_logs()
    );

    // Clear fault -> fresh pinned job on W1 succeeds with oracle parity.
    fault_clear_all(&node1.sb);
    let pin_ok_dir = home3.sb.path("d-pinned-ok-out");
    let pin_ok_params = sequence_params(
        &pin_ok_dir,
        &pin_frames,
        RENDER_W,
        RENDER_H,
        Some(&wid1),
    );
    let pin_ok_out = run_ba_json_cmd(
        &home3.sb,
        "film",
        "render.sequence",
        &pin_ok_params,
        &[],
        Duration::from_secs(90),
        prop,
    );
    let pin_ok = ok_json(&pin_ok_out, prop);
    assert_eq_frames(&pin_ok, pin_frames.len(), prop, "pinned recovery");
    verify_frame_dir(&pin_ok_dir, &pin_frames, RENDER_W, RENDER_H, prop);
    verify_oracle_parity(
        &pin_ok_dir,
        oracle.path(),
        &pin_frames,
        RENDER_W,
        RENDER_H,
        prop,
    );
    wait_worker_idle_empty(home3, &wid1, Duration::from_secs(30), prop);
    assert_no_render_children(node1, Duration::from_secs(20), prop);

    // Cloud-only with two ephemeral invites both exiting 89 -> bounded failure.
    let e1 = spawn_invited_worker(prop, home3, &fault_bins, "t26-p06-d-e1", "d-e1-join");
    let e2 = spawn_invited_worker(prop, home3, &fault_bins, "t26-p06-d-e2", "d-e2-join");
    for w in [&e1, &e2] {
        fault_clear_all(&w.node.sb);
        fault_set_exit89_loop(&w.node.sb, true);
        fault_set_exit89_stderr(&w.node.sb, "scene_open kernels device_init");
    }
    let cloud_fail_dir = home3.sb.path("d-cloud-fail-out");
    let cloud_fail_params = sequence_params(
        &cloud_fail_dir,
        &pin_frames,
        RENDER_W,
        RENDER_H,
        None,
    );
    let cloud_invites = format!("{},{}", e1.invite_id, e2.invite_id);
    let cloud_started = Instant::now();
    let cloud_fail_out = run_ba_json_cmd(
        &home3.sb,
        "film",
        "render.sequence",
        &cloud_fail_params,
        &["--cloud-only", "--invite", cloud_invites.as_str()],
        Duration::from_secs(60),
        prop,
    );
    assert_cycles_render_failed_envelope(&cloud_fail_out, prop);
    assert!(
        cloud_started.elapsed() < Duration::from_secs(30),
        "{prop}: cloud-only all-fail did not fail bounded ({:?})",
        cloud_started.elapsed()
    );
    assert_no_png_written(&cloud_fail_dir, prop);
    assert_eq!(
        fault_node_cycles_count(&e1.node.sb),
        FAULT_CYCLES_LIVE_RESTART_BUDGET,
        "{prop}: cloud-only W1 loop worker must be declined once after the bounded inner restart budget"
    );
    assert_eq!(
        fault_node_cycles_count(&e2.node.sb),
        FAULT_CYCLES_LIVE_RESTART_BUDGET,
        "{prop}: cloud-only W2 loop worker must be declined once after the bounded inner restart budget"
    );
    wait_worker_idle_empty(home3, &e1.wid, Duration::from_secs(30), prop);
    wait_worker_idle_empty(home3, &e2.wid, Duration::from_secs(30), prop);
    assert_no_render_children(&e1.node, Duration::from_secs(20), prop);
    assert_no_render_children(&e2.node, Duration::from_secs(20), prop);
    assert_no_render_children(home3, Duration::from_secs(20), prop);
    assert_no_sandbox_zombies(&e1.node.sb, Duration::from_secs(5), prop);
    assert_no_sandbox_zombies(&e2.node.sb, Duration::from_secs(5), prop);
    assert!(
        home3.status().ok().is_some_and(|st| {
            st.pointer("/farm/jobs")
                .and_then(Value::as_array)
                .is_none_or(|jobs| jobs.iter().all(|j| j["stage"] != json!("render")))
        }),
        "{prop}: cloud-only all-fail left a hung job: {}",
        home3.dump_logs()
    );
    let mut ew = [e1, e2];
    stop_invited_workers(&mut ew);
    drop(ew);
    drop(cluster3);
}

// ---------------------------------------------------------------------------
// Scenario E: cloud-mock provider outage, lease-expiry rollover, down outage
// ---------------------------------------------------------------------------

struct CloudLab {
    home: FarmNode,
    worker: FarmNode,
    wid: String,
}

fn cloud_lab(prop: &str, label: &str, bins: &Bins, mock: &CloudMock) -> CloudLab {
    let sb = new_cloud_home(label, bins, mock)
        .unwrap_or_else(|e| panic!("{prop}: create cloud home: {e:#}"));
    let home = FarmNode {
        name: "home".to_owned(),
        sb,
    };
    let worker = FarmNode::with_policy(
        &format!("{label}-w"),
        "w0",
        &json!({"loopback": true, "device": "CPU"}),
        SandboxOpts {
            bins: Some(bins.clone()),
            timeout: Some(Duration::from_secs(90)),
            ..SandboxOpts::default()
        },
    )
    .unwrap_or_else(|e| panic!("{prop}: create keepalive worker: {e:#}"));
    let wid = worker
        .id()
        .unwrap_or_else(|e| panic!("{prop}: keepalive worker id: {e:#}"));
    let host_out = host_ticket(&home, "film", &wid);
    host_out.assert_ok(prop);
    let ticket = host_out.stdout.trim().to_owned();
    if !ticket.is_empty() {
        let joined = join_stdin(&worker, &ticket);
        joined.assert_ok(prop);
    }
    wait_worker_idle_empty(&home, &wid, Duration::from_secs(60), prop);
    CloudLab { home, worker, wid }
}

fn stop_cloud_lab(lab: &mut CloudLab, prop: &str) {
    let _ = lab.wid.as_str();
    lab.worker.sb.stop_all();
    lab.home.sb.stop_all();
    assert_no_sandbox_procs(&lab.worker.sb, Duration::from_secs(20), prop);
    assert_no_sandbox_procs(&lab.home.sb, Duration::from_secs(20), prop);
}

fn cloud_summary(lab: &CloudLab, prop: &str) -> Value {
    let out = lab
        .home
        .sb
        .ba(&["status"])
        .unwrap_or_else(|e| panic!("{prop}: ba status: {e:#}"));
    let status = ok_json(&out, prop);
    status
        .pointer("/farm/cloud_summary")
        .cloned()
        .unwrap_or_else(|| panic!("{prop}: ba status missing /farm/cloud_summary: {status}"))
}

fn assert_cloud_summary_active(lab: &CloudLab, min_pods: u64, prop: &str) -> Value {
    let summary = cloud_summary(lab, prop);
    let active = summary["active_pods"]
        .as_u64()
        .unwrap_or_else(|| panic!("{prop}: cloud_summary.active_pods missing: {summary}"));
    assert!(
        active >= min_pods,
        "{prop}: cloud_summary.active_pods={active} < {min_pods}: {summary}"
    );
    let hourly = summary["usd_per_hour"]
        .as_f64()
        .unwrap_or_else(|| panic!("{prop}: cloud_summary.usd_per_hour missing: {summary}"));
    assert!(
        hourly > 0.0,
        "{prop}: cloud_summary.usd_per_hour must be > 0 while pods active: {summary}"
    );
    assert!(
        summary["spent_usd"].as_f64().is_some(),
        "{prop}: cloud_summary.spent_usd missing: {summary}"
    );
    assert!(
        summary.get("headroom_micro_hr").is_some(),
        "{prop}: cloud_summary.headroom_micro_hr missing: {summary}"
    );
    summary
}

fn assert_cloud_summary_zero(lab: &CloudLab, prop: &str) -> Value {
    let mut last = Value::Null;
    let summary = wait_until_some(
        Duration::from_secs(10),
        Duration::from_millis(100),
        &format!("{prop}: cloud_summary settles to 0 pods and $0.00/hr"),
        || {
            let summary = cloud_summary(lab, prop);
            last = summary.clone();
            (summary["active_pods"].as_u64() == Some(0)
                && summary["usd_per_hour"].as_f64() == Some(0.0))
            .then_some(summary)
        },
    )
    .unwrap_or_else(|e| {
        panic!("{prop}: {e:#}; last cloud_summary={last}")
    });
    assert_eq!(
        summary["active_pods"].as_u64(),
        Some(0),
        "{prop}: cloud_summary.active_pods after down: {summary}"
    );
    assert_eq!(
        summary["usd_per_hour"].as_f64(),
        Some(0.0),
        "{prop}: cloud_summary.usd_per_hour after down: {summary}"
    );
    assert!(
        summary["spent_usd"].as_f64().is_some(),
        "{prop}: cloud_summary.spent_usd missing after down: {summary}"
    );
    assert!(
        summary.get("headroom_micro_hr").is_some(),
        "{prop}: cloud_summary.headroom_micro_hr missing after down: {summary}"
    );
    summary
}

fn committed_png_count(dir: &Path) -> usize {
    dir_entries(dir)
        .into_iter()
        .filter(|n| n.starts_with("frame_") && n.ends_with(".png"))
        .count()
}

fn clear_mock_faults(mock: &CloudMock) {
    let mut g = mock.lock();
    g.stockout.clear();
    g.quote_faults.clear();
    g.create_faults.clear();
    g.list_faults.clear();
    g.status_faults.clear();
    g.delete_faults.clear();
}

fn http_500_action() -> HttpAction {
    HttpAction::Reply(HttpResponse::json(
        500,
        &json!({"detail": "internal error"}),
    ))
}

#[test]
#[ignore = "cloud-mock"]
fn cloud_mock_bb_26_06_provider_outage_and_lease_expiry_rollover() {
    let prop = "P-BB-26-06-E";
    let bins = require_cloud_mock(prop);
    let Some(real_cycles) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let slow = SlowCyclesRuntime::from_bins(&bins, &real_cycles, 0.0, "p06-e")
        .unwrap_or_else(|e| panic!("{prop}: slow cycles runtime: {e:#}"));
    let width = 96u32;
    let height = 96u32;
    let frames_max: Vec<i32> = (0..12).collect();
    let oracle = local_oracle_scene(ANIM_CUBE_BLOOD, &frames_max, width, height, prop);

    // ---- Part 1: provider outage mid cloud-only render + failed reconcile/down.
    {
        let mock = CloudMock::new(Api::Runpod, slow.bins.clone())
            .unwrap_or_else(|e| panic!("{prop}: cloud mock 1: {e:#}"));
        let mut lab = cloud_lab(prop, "t26-p06-e1", &slow.bins, &mock);
        let _ = install_lab(&lab.home.sb, Api::Runpod, &["--max-instances", "3"], prop);
        install_scene(&lab.home.sb, "film", prop, ANIM_CUBE_BLOOD);
        mock.lock().pod_cycles_delay_s = 0.8;
        clear_node_cycles_invocations(&lab.home.sb);
        clear_node_cycles_invocations(&lab.worker.sb);
        let frames1: Vec<i32> = (0..8).collect();
        let out_dir1 = lab.home.sb.path("e1-out");
        let out_dir1_s = path_str(&out_dir1);
        let mut cmd = lab.home.sb.ba_cmd();
        cmd.args([
            "--session",
            "film",
            "render.sequence",
            "--provider",
            "lab",
            "--preset",
            "rtx5090",
            "--count",
            "2",
            "--cloud-only",
            "--keep-warm",
            "60s",
            "--width",
            "96",
            "--height",
            "96",
            "--frame_start",
            "0",
            "--frame_end",
            "7",
            "--samples",
            "1",
            "--out_dir",
            out_dir1_s.as_str(),
        ]);
        let mut child = ChildGuard::spawn(cmd, &lab.home.sb.logs_dir, "p06-e1-render")
            .expect("spawn E1 cloud render");
        wait_until_some(
            Duration::from_secs(90),
            Duration::from_millis(50),
            &format!("{prop}: E1 two pods rendering"),
            || {
                (mock.active_owned_pods() == 2
                    && mock.live_worker_pods() == 2
                    && committed_png_count(&out_dir1) >= 1)
                    .then_some(())
            },
        )
        .unwrap_or_else(|e| {
            panic!(
                "{prop}: E1 render did not start: {e:#}\nstdout:\n{}\nstderr:\n{}",
                child.stdout_text(),
                child.stderr_text()
            )
        });
        assert_cloud_summary_active(&lab, 2, prop);

        // Inject provider HTTP 500s and a deleting pod that refuses termination.
        {
            let mut g = mock.lock();
            g.list_faults.push_back(http_500_action());
            g.status_faults.push_back(http_500_action());
            g.status_faults.push_back(http_500_action());
            g.delete_faults.push_back(DeleteFault::KeepAlive(HttpAction::Reply(
                HttpResponse::json(500, &json!({"detail": "internal error"})),
            )));
        }
        // Concurrent reconcile against a closed port -> real ECONNREFUSED.
        let closed = closed_local_addr();
        let rec_closed = lab
            .home
            .sb
            .ba_env(
                &[
                    "--session",
                    "film",
                    "farm",
                    "reconcile",
                    "--provider",
                    "lab",
                ],
                &[("BAKU_FARM_MOCK_HTTP", Some(closed.as_str()))],
            )
            .expect("run closed-port farm reconcile");
        assert_redacted(&rec_closed, prop);
        assert!(
            !rec_closed.success(),
            "{prop}: closed-port reconcile unexpectedly succeeded:\n{}",
            rec_closed.summary()
        );
        let closed_env = err_envelope(&rec_closed, prop);
        let closed_msg = closed_env
            .pointer("/error/message")
            .and_then(Value::as_str)
            .unwrap_or("");
        assert!(
            closed_msg.contains("provider connection failed"),
            "{prop}: closed-port reconcile error did not report provider connection failed: {closed_env}"
        );
        // A live-mock reconcile while status_faults return HTTP 500 must fail
        // bounded and retain every reservation for later recovery.
        let rec_mock = run_ba_args(
            &lab.home.sb,
            &["--session", "film", "farm", "reconcile", "--provider", "lab"],
            Duration::from_secs(60),
            prop,
        );
        assert_redacted(&rec_mock, prop);
        if !rec_mock.success() {
            let _ = err_envelope(&rec_mock, prop);
        }
        let ledger_mid =
            read_ledger(&lab.home.sb, "lab").unwrap_or_else(|e| panic!("{prop}: mid ledger: {e:#}"));
        assert_eq!(
            ledger_mid["instances"].as_array().map_or(0, Vec::len),
            2,
            "{prop}: failed reconcile dropped reservations: {ledger_mid}"
        );

        let timeout = Duration::from_secs(240);
        let started = Instant::now();
        let status = wait_until_some(
            timeout,
            Duration::from_millis(50),
            &format!("{prop}: E1 cloud render exit"),
            || {
                if started.elapsed() > timeout {
                    return None;
                }
                child.try_wait()
            },
        )
        .unwrap_or_else(|e| {
            panic!(
                "{prop}: E1 wait render exit: {e:#}\nstdout:\n{}\nstderr:\n{}",
                child.stdout_text(),
                child.stderr_text()
            )
        });
        let stdout = child.stdout_text();
        let stderr = child.stderr_text();
        assert!(
            status.success(),
            "{prop}: E1 healthy in-flight cloud render failed ({status:?})\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
        let result = parse_child_result(&stdout, prop);
        assert_eq_frames(&result, frames1.len(), prop, "E1 cloud render");
        verify_frame_dir(&out_dir1, &frames1, width, height, prop);
        verify_oracle_parity(&out_dir1, oracle.path(), &frames1, width, height, prop);
        assert_eq!(
            node_cycles_invocations(&lab.home.sb),
            0,
            "{prop}: cloud-only render invoked home local Cycles"
        );
        let job1 = wait_farm_job(
            &lab.home,
            Duration::from_secs(20),
            "E1 cloud job complete",
            prop,
            |j| {
                j["session"] == json!("film")
                    && j["total"].as_u64() == Some(frames1.len() as u64)
                    && j["stage"] == json!("complete")
                    && j["verified"].as_u64() == Some(frames1.len() as u64)
            },
        );
        assert_eq!(job1["home_frames"].as_u64(), Some(0), "{prop}: {job1}");
        assert_eq!(job1["skip_home"], json!(true), "{prop}: {job1}");
        verify_partition(&job1, frames1.len() as u64, prop);
        assert_eq!(
            mock.active_owned_pods(),
            2,
            "{prop}: keep-warm pods did not survive E1 render"
        );
        let ledger_after = read_ledger(&lab.home.sb, "lab")
            .unwrap_or_else(|e| panic!("{prop}: post-render ledger: {e:#}"));
        assert_eq!(
            ledger_after["instances"].as_array().map_or(0, Vec::len),
            2,
            "{prop}: ledger did not retain unconfirmed pods: {ledger_after}"
        );
        // Re-arm provider list/DELETE faults (background watcher may have
        // consumed earlier ones) and exercise them through a failed down.
        {
            let mut g = mock.lock();
            g.list_faults.push_back(http_500_action());
            g.delete_faults.push_back(DeleteFault::KeepAlive(HttpAction::Reply(
                HttpResponse::json(500, &json!({"detail": "internal error"})),
            )));
        }
        let down_faulted = farm_down(&lab.home.sb, "film", "lab");
        assert_redacted(&down_faulted, prop);
        assert!(
            !down_faulted.success(),
            "{prop}: faulted farm down unexpectedly succeeded:\n{}",
            down_faulted.summary()
        );
        let down_env = err_envelope(&down_faulted, prop);
        let down_msg = down_env
            .pointer("/error/message")
            .and_then(Value::as_str)
            .unwrap_or("");
        assert!(
            down_msg.contains("cloud termination still pending"),
            "{prop}: faulted down missing pending wording: {down_env}"
        );
        let ledger_retained = read_ledger(&lab.home.sb, "lab")
            .unwrap_or_else(|e| panic!("{prop}: retained ledger: {e:#}"));
        let retained_rows = ledger_retained["instances"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        assert!(
            !retained_rows.is_empty(),
            "{prop}: faulted down dropped all unconfirmed reservations: {ledger_retained}"
        );
        assert!(
            retained_rows.iter().any(|row| row["retiring"] == json!(true)),
            "{prop}: retained rows lack retiring=true: {ledger_retained}"
        );
        assert!(
            mock.active_owned_pods() >= 1,
            "{prop}: provider pods disappeared despite KeepAlive fault"
        );
        assert!(
            no_held_use_locks(&lab.home.sb),
            "{prop}: permanently held cloud use lock after faulted down"
        );

        clear_mock_faults(&mock);
        let rec = farm_reconcile(&lab.home.sb, "film", "lab");
        assert_redacted(&rec, prop);
        let _ = ok_json(&rec, prop);
        let down = farm_down(&lab.home.sb, "film", "lab");
        assert_redacted(&down, prop);
        let down_json = ok_json(&down, prop);
        assert_eq!(down_json["instances"], json!([]), "{prop}: E1 down: {down_json}");
        wait_until(
            Duration::from_secs(45),
            Duration::from_millis(100),
            &format!("{prop}: E1 pods retired"),
            || {
                mock.active_owned_pods() == 0
                    && mock.live_worker_pods() == 0
                    && mock.all_recorded_pids_dead()
            },
        )
        .unwrap_or_else(|e| panic!("{prop}: {e:#}"));
        let ledger_final = read_ledger(&lab.home.sb, "lab")
            .unwrap_or_else(|e| panic!("{prop}: final E1 ledger: {e:#}"));
        assert_eq!(ledger_final["instances"], json!([]), "{prop}: {ledger_final}");
        assert_cloud_summary_zero(&lab, prop);
        assert!(no_use_locks(&lab.home.sb), "{prop}: E1 orphan .use lock");
        mock.assert_clean(prop);
        lab.home.sb.shutdown_session("film");
        stop_cloud_lab(&mut lab, prop);
        mock.assert_clean(prop);
    }

    // ---- Part 2: lease-expiry rollover mid-batch (Pod 1 expires, Pod 2 finishes).
    {
        let mock = CloudMock::new(Api::Runpod, slow.bins.clone())
            .unwrap_or_else(|e| panic!("{prop}: cloud mock 2: {e:#}"));
        let mut lab = cloud_lab(prop, "t26-p06-e2", &slow.bins, &mock);
        let _ = install_lab(
            &lab.home.sb,
            Api::Runpod,
            &[
                "--max-instances",
                "3",
                "--idle-shutdown-s",
                "30",
                "--max-lifetime-s",
                "30",
            ],
            prop,
        );
        install_scene(&lab.home.sb, "film", prop, ANIM_CUBE_BLOOD);
        let up = farm_up(&lab.home.sb, "film", "lab", "rtx5090", 1, "30s", &[]);
        assert_redacted(&up, prop);
        let up_json = ok_json(&up, prop);
        assert_eq!(up_json["created"].as_u64(), Some(1), "{prop}: E2 farm up: {up_json}");
        wait_until(
            Duration::from_secs(30),
            Duration::from_millis(50),
            &format!("{prop}: E2 Pod 1 live"),
            || mock.active_owned_pods() == 1 && mock.live_worker_pods() == 1,
        )
        .unwrap_or_else(|e| panic!("{prop}: {e:#}"));
        let ledger0 = read_ledger(&lab.home.sb, "lab")
            .unwrap_or_else(|e| panic!("{prop}: E2 prewarm ledger: {e:#}"));
        let rows0 = ledger0["instances"].as_array().cloned().unwrap_or_default();
        assert_eq!(rows0.len(), 1, "{prop}: E2 prewarm rows: {ledger0}");
        let pod1_id = rows0[0]["id"].as_str().expect("pod1 id").to_owned();
        let pod1_started = rows0[0]["started_at"].as_u64().expect("pod1 started_at");
        let expires = rows0[0]["expires_at"].as_u64().expect("pod1 expires_at");
        assert_eq!(
            expires,
            pod1_started + 30,
            "{prop}: E2 max-lifetime expires_at not applied: {ledger0}"
        );
        let pod1_pid = mock
            .lock()
            .machines
            .iter()
            .find(|m| m.id == pod1_id)
            .and_then(|m| m.pid)
            .unwrap_or_else(|| panic!("{prop}: Pod 1 pid missing"));
        // Give both pods the same per-frame CPU delay; Pod 2 inherits the mock delay.
        mock.lock().pod_cycles_delay_s = 1.7;
        {
            let guard = mock.lock();
            let machine = guard
                .machines
                .iter()
                .find(|m| m.id == pod1_id)
                .expect("Pod 1 machine");
            if let Some(pod) = machine.pod.as_ref() {
                set_node_cycles_delay(&pod.sb, 1.7);
            }
        }
        wait_until(
            Duration::from_secs(25),
            Duration::from_millis(100),
            &format!("{prop}: E2 Pod 1 prewarm age ~18s"),
            || unix_now() >= pod1_started + 18,
        )
        .unwrap_or_else(|e| panic!("{prop}: {e:#}"));

        let frames2: Vec<i32> = (0..12).collect();
        let out_dir2 = lab.home.sb.path("e2-out");
        let out_dir2_s = path_str(&out_dir2);
        let mut cmd = lab.home.sb.ba_cmd();
        cmd.args([
            "--session",
            "film",
            "render.sequence",
            "--provider",
            "lab",
            "--preset",
            "rtx5090",
            "--count",
            "2",
            "--cloud-only",
            "--width",
            "96",
            "--height",
            "96",
            "--frame_start",
            "0",
            "--frame_end",
            "11",
            "--samples",
            "1",
            "--out_dir",
            out_dir2_s.as_str(),
        ]);
        let mut child = ChildGuard::spawn(cmd, &lab.home.sb.logs_dir, "p06-e2-render")
            .expect("spawn E2 cloud render");
        wait_until(
            Duration::from_secs(30),
            Duration::from_millis(50),
            &format!("{prop}: E2 Pod 2 created (2 active pods)"),
            || mock.active_owned_pods() == 2 && mock.live_worker_pods() == 2,
        )
        .unwrap_or_else(|e| {
            panic!(
                "{prop}: E2 scale-up failed: {e:#}\nstdout:\n{}\nstderr:\n{}",
                child.stdout_text(),
                child.stderr_text()
            )
        });
        let mut pod1_exited_while_running = false;
        let mut frames_at_pod1_exit = 0usize;
        wait_until_some(
            Duration::from_secs(40),
            Duration::from_millis(50),
            &format!("{prop}: E2 Pod 1 expires and exits mid-batch"),
            || {
                let active = mock.active_pod_ids();
                let pod1_alive = active.iter().any(|id| id == &pod1_id) || process_alive(pod1_pid);
                if !pod1_alive {
                    frames_at_pod1_exit = committed_png_count(&out_dir2);
                    pod1_exited_while_running = child.try_wait().is_none();
                    return Some(());
                }
                None
            },
        )
        .unwrap_or_else(|e| {
            panic!(
                "{prop}: {e:#}; active={:?} stdout={} stderr={}",
                mock.active_pod_ids(),
                child.stdout_text(),
                child.stderr_text()
            )
        });
        assert!(
            pod1_exited_while_running || frames_at_pod1_exit < frames2.len(),
            "{prop}: Pod 1 did not expire before batch completion (frames={frames_at_pod1_exit})"
        );
        let status = wait_until_some(
            Duration::from_secs(60),
            Duration::from_millis(50),
            &format!("{prop}: E2 cloud render exit"),
            || child.try_wait(),
        )
        .unwrap_or_else(|e| {
            panic!(
                "{prop}: E2 wait render exit: {e:#}\nstdout:\n{}\nstderr:\n{}",
                child.stdout_text(),
                child.stderr_text()
            )
        });
        let stdout = child.stdout_text();
        let stderr = child.stderr_text();
        assert!(
            status.success(),
            "{prop}: E2 lease rollover render failed ({status:?})\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
        let result = parse_child_result(&stdout, prop);
        assert_eq_frames(&result, frames2.len(), prop, "E2 rollover render");
        verify_frame_dir(&out_dir2, &frames2, width, height, prop);
        verify_oracle_parity(&out_dir2, oracle.path(), &frames2, width, height, prop);
        assert!(
            !process_alive(pod1_pid),
            "{prop}: expired Pod 1 pid {pod1_pid} still alive"
        );
        assert_eq!(
            mock.counts().creates,
            2,
            "{prop}: expected prewarm reuse + exactly one new Pod 2 create: {:?}",
            mock.counts()
        );
        let job2 = wait_farm_job(
            &lab.home,
            Duration::from_secs(20),
            "E2 rollover job complete",
            prop,
            |j| {
                j["session"] == json!("film")
                    && j["total"].as_u64() == Some(frames2.len() as u64)
                    && j["stage"] == json!("complete")
                    && j["verified"].as_u64() == Some(frames2.len() as u64)
            },
        );
        assert_eq!(job2["home_frames"].as_u64(), Some(0), "{prop}: {job2}");
        assert_eq!(job2["skip_home"].as_bool(), Some(true), "{prop}: {job2}");
        verify_partition(&job2, frames2.len() as u64, prop);
        wait_until(
            Duration::from_secs(45),
            Duration::from_millis(100),
            &format!("{prop}: E2 pods retired"),
            || {
                mock.active_owned_pods() == 0
                    && mock.live_worker_pods() == 0
                    && mock.all_recorded_pids_dead()
            },
        )
        .unwrap_or_else(|e| panic!("{prop}: {e:#}"));
        let rec = farm_reconcile(&lab.home.sb, "film", "lab");
        assert_redacted(&rec, prop);
        let _ = ok_json(&rec, prop);
        let down = farm_down(&lab.home.sb, "film", "lab");
        assert_redacted(&down, prop);
        let down_json = ok_json(&down, prop);
        assert_eq!(down_json["instances"], json!([]), "{prop}: E2 down: {down_json}");
        let ledger_final = read_ledger(&lab.home.sb, "lab")
            .unwrap_or_else(|e| panic!("{prop}: E2 final ledger: {e:#}"));
        assert_eq!(ledger_final["instances"], json!([]), "{prop}: {ledger_final}");
        assert_cloud_summary_zero(&lab, prop);
        assert!(no_use_locks(&lab.home.sb), "{prop}: E2 orphan .use lock");
        mock.assert_clean(prop);
        lab.home.sb.shutdown_session("film");
        stop_cloud_lab(&mut lab, prop);
        mock.assert_clean(prop);
    }

    // ---- Part 3: outage during farm down with two warm pods.
    {
        let mock = CloudMock::new(Api::Runpod, slow.bins.clone())
            .unwrap_or_else(|e| panic!("{prop}: cloud mock 3: {e:#}"));
        let mut lab = cloud_lab(prop, "t26-p06-e3", &slow.bins, &mock);
        let _ = install_lab(&lab.home.sb, Api::Runpod, &["--max-instances", "3"], prop);
        let up = farm_up(&lab.home.sb, "film", "lab", "rtx5090", 2, "120s", &[]);
        assert_redacted(&up, prop);
        let up_json = ok_json(&up, prop);
        assert_eq!(up_json["created"].as_u64(), Some(2), "{prop}: E3 farm up: {up_json}");
        wait_until(
            Duration::from_secs(30),
            Duration::from_millis(50),
            &format!("{prop}: E3 two warm pods"),
            || mock.active_owned_pods() == 2 && mock.live_worker_pods() == 2,
        )
        .unwrap_or_else(|e| panic!("{prop}: {e:#}"));
        assert_cloud_summary_active(&lab, 2, prop);
        let ledger0 = read_ledger(&lab.home.sb, "lab")
            .unwrap_or_else(|e| panic!("{prop}: E3 ledger: {e:#}"));
        let rows0 = ledger0["instances"].as_array().cloned().unwrap_or_default();
        assert_eq!(rows0.len(), 2, "{prop}: E3 warm rows: {ledger0}");
        let original_ids: BTreeSet<String> = rows0
            .iter()
            .filter_map(|r| r["id"].as_str().map(str::to_owned))
            .collect();
        assert_eq!(original_ids.len(), 2, "{prop}: E3 pod ids: {ledger0}");

        // Conn-refused farm down leaves both warm pods untouched in the ledger.
        let closed = closed_local_addr();
        let down_closed = lab
            .home
            .sb
            .ba_env(
                &["--session", "film", "farm", "down", "--provider", "lab"],
                &[("BAKU_FARM_MOCK_HTTP", Some(closed.as_str()))],
            )
            .expect("run closed-port farm down");
        assert_redacted(&down_closed, prop);
        assert!(
            !down_closed.success(),
            "{prop}: closed-port farm down unexpectedly succeeded:\n{}",
            down_closed.summary()
        );
        let closed_env = err_envelope(&down_closed, prop);
        let closed_msg = closed_env
            .pointer("/error/message")
            .and_then(Value::as_str)
            .unwrap_or("");
        assert!(
            closed_msg.contains("provider connection failed"),
            "{prop}: closed-port down error: {closed_env}"
        );
        assert_eq!(mock.active_owned_pods(), 2, "{prop}: closed-port down deleted pods");
        let ledger_closed = read_ledger(&lab.home.sb, "lab")
            .unwrap_or_else(|e| panic!("{prop}: E3 ledger after closed down: {e:#}"));
        assert_eq!(
            ledger_closed["instances"].as_array().map_or(0, Vec::len),
            2,
            "{prop}: closed-port down changed ledger: {ledger_closed}"
        );

        // First provider DELETE returns 500 KeepAlive; surviving pod stays retiring.
        mock.lock().delete_faults.push_back(DeleteFault::KeepAlive(
            HttpAction::Reply(HttpResponse::json(
                500,
                &json!({"detail": "internal error"}),
            )),
        ));
        let down_faulted = farm_down(&lab.home.sb, "film", "lab");
        assert_redacted(&down_faulted, prop);
        down_faulted.assert_exit(prop, 2);
        let down_env = err_envelope(&down_faulted, prop);
        let down_msg = down_env
            .pointer("/error/message")
            .and_then(Value::as_str)
            .unwrap_or("");
        assert!(
            down_msg.contains("cloud termination still pending"),
            "{prop}: E3 down missing pending wording: {down_env}"
        );
        assert!(
            down_msg.contains("provider terminate failed"),
            "{prop}: E3 down missing terminate failure: {down_env}"
        );
        assert_eq!(
            mock.active_owned_pods(),
            1,
            "{prop}: expected exactly one surviving provider pod after KeepAlive"
        );
        assert_eq!(mock.live_worker_pods(), 1, "{prop}: surviving pod worker state");
        assert_eq!(
            mock.counts().deletes,
            1,
            "{prop}: KeepAlive must not count a provider delete: {:?}",
            mock.counts()
        );
        let ledger_retained = read_ledger(&lab.home.sb, "lab")
            .unwrap_or_else(|e| panic!("{prop}: E3 retained ledger: {e:#}"));
        let rows = ledger_retained["instances"].as_array().cloned().unwrap_or_default();
        assert_eq!(rows.len(), 1, "{prop}: surviving row lost: {ledger_retained}");
        assert_eq!(rows[0]["retiring"], json!(true), "{prop}: {ledger_retained}");
        let survivor_id = rows[0]["id"].as_str().expect("survivor id").to_owned();
        assert!(
            original_ids.contains(&survivor_id),
            "{prop}: unexpected surviving pod id {survivor_id}"
        );

        clear_mock_faults(&mock);
        let rec = farm_reconcile(&lab.home.sb, "film", "lab");
        assert_redacted(&rec, prop);
        let rec_json = ok_json(&rec, prop);
        assert_eq!(rec_json["instances"], json!([]), "{prop}: E3 reconcile: {rec_json}");
        let down = farm_down(&lab.home.sb, "film", "lab");
        assert_redacted(&down, prop);
        let down_json = ok_json(&down, prop);
        assert_eq!(down_json["instances"], json!([]), "{prop}: E3 down: {down_json}");
        wait_until(
            Duration::from_secs(45),
            Duration::from_millis(100),
            &format!("{prop}: E3 pods retired"),
            || {
                mock.active_owned_pods() == 0
                    && mock.live_worker_pods() == 0
                    && mock.all_recorded_pids_dead()
            },
        )
        .unwrap_or_else(|e| panic!("{prop}: {e:#}"));
        let ledger_final = read_ledger(&lab.home.sb, "lab")
            .unwrap_or_else(|e| panic!("{prop}: E3 final ledger: {e:#}"));
        assert_eq!(ledger_final["instances"], json!([]), "{prop}: {ledger_final}");
        assert_cloud_summary_zero(&lab, prop);
        let status = farm_status(&lab.home.sb, "film", "lab", prop);
        assert_eq!(status["instances"], json!([]), "{prop}: E3 status: {status}");
        assert!(no_use_locks(&lab.home.sb), "{prop}: E3 orphan .use lock");
        mock.assert_clean(prop);
        lab.home.sb.shutdown_session("film");
        stop_cloud_lab(&mut lab, prop);
        mock.assert_clean(prop);
    }
}