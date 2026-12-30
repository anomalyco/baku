//! Idle checkpoints protect authoring state. The independent GPU test
//! rotates five live authors through two renderer permits. Both exercise
//! real daemons with isolated config, runtime, scratch and slot prefixes.

use ba_supervisor::ba_protocol::config::{
    DEFAULT_MAX_GPU_SESSIONS, DEFAULT_MAX_PARKED_BYTES, DEFAULT_PARKED_TTL_SECS, HOST_POLICY_KEYS,
};
use ba_supervisor::ba_protocol::{BaConfig, Request, Response, write_frame};
use ba_supervisor::residency::Permit;
use ba_supervisor::{DaemonLauncher, SessionClient, SessionManager};
use image::{Rgba, RgbaImage};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

mod common;

const K: usize = 3;
const GIB: u64 = 1024 * 1024 * 1024;
/// Idle limit of the park-by-expiry tests: comfortably past a slow, contended Blender boot (the
/// idle clock starts with the process, not with its first command), so the park is triggered by
/// the test's last command and not by a boot that took longer than the limit.
const IDLE: u64 = 10;
const NAMES: [&str; 5] = ["park-a", "park-b", "park-c", "park-d", "park-e"];

struct Tmp(PathBuf);

impl Tmp {
    fn new(tag: &str) -> Self {
        Self(common::root(&format!("parking-{tag}")))
    }
}

impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Stops every session of the test's runtime dir, even on panic.
struct Cleanup(SessionManager);

impl Drop for Cleanup {
    fn drop(&mut self) {
        for name in NAMES {
            let _ = self.0.stop(name);
        }
        for record in self.0.list_records() {
            let _ = self.0.stop(&record.session_id);
        }
    }
}

fn slot_prefix(root: &Path) -> PathBuf {
    root.join("slots").join("gpu-slot")
}

fn manager(root: &Path, gpu: bool) -> SessionManager {
    // Shared hardware CI admits at most two simultaneous GPU contexts.
    manager_with(root, gpu, if gpu { 2 } else { K }, 3600, 4 * GIB)
}

/// A manager whose renderers share `max_sessions` slots. Authors park on idle and
/// end after `idle_secs` idle, storing at most `max_parked_bytes` per parked session.
fn manager_with(
    root: &Path,
    gpu: bool,
    max_sessions: usize,
    idle_secs: u64,
    max_parked_bytes: u64,
) -> SessionManager {
    let prefix = slot_prefix(root);
    let config_file = root.join("config.json");
    std::fs::write(
        &config_file,
        json!({
            "gpu": gpu,
            "gpu_slots": 2,
            "gpu_min_free_mib": 0,
            "gpu_slot_prefix": prefix.display().to_string(),
            "idle_shutdown_secs": idle_secs,
            "max_gpu_sessions": max_sessions,
            "max_parked_bytes": max_parked_bytes,
            "parked_ttl_secs": 24 * 60 * 60,
        })
        .to_string(),
    )
    .unwrap();
    let base = BaConfig {
        cache_dir: Some(root.join("cache")),
        idle_shutdown_secs: idle_secs,
        gpu_slot_prefix: Some(prefix.clone()),
        max_gpu_sessions: max_sessions,
        max_parked_bytes,
        parked_ttl_secs: 24 * 60 * 60,
        ..Default::default()
    };
    let mut manager = SessionManager::new(Some(root.join("rt")), base);
    let launcher = DaemonLauncher::new(common::daemon_bin())
        .env("BAKU_CONFIG", config_file.as_os_str())
        .env("BAKU_GPU_SLOT_PREFIX", prefix.as_os_str())
        .env("BAKU_GPU_SLOTS", "2")
        .env("BAKU_GPU_MIN_FREE_MIB", "0")
        .env("HOME", root.join("home").as_os_str())
        .env("XDG_CACHE_HOME", root.join("cache").as_os_str());
    manager.set_daemon_launcher(if gpu {
        launcher
    } else {
        launcher.arg("--park-on-idle")
    });
    manager.set_init_gpu(gpu);
    manager
}

fn call(client: &SessionClient, cmd: &str, params: Value) -> Value {
    client
        .call(cmd, params.clone())
        .unwrap_or_else(|e| panic!("{cmd} {params}: {e}"))
}

fn script(client: &SessionClient, code: &str) -> Value {
    call(
        client,
        "script.run",
        json!({"code": code, "timeout_ms": 180_000}),
    )["result"]
        .clone()
}

fn live_pids(manager: &SessionManager) -> Vec<u32> {
    NAMES
        .iter()
        .filter(|name| manager.read_record(name).is_some())
        .filter_map(|name| manager.liveness(name).ok().and_then(|l| l.pid()))
        .collect()
}

fn daemon_pid(manager: &SessionManager, name: &str) -> u32 {
    manager
        .liveness(name)
        .expect("liveness")
        .pid()
        .unwrap_or_else(|| panic!("{name} has no live daemon"))
}

fn process_gone(pid: u32) -> bool {
    common::process_gone(pid)
}

/// The renderer pid a session.ping reports (None before it has one, or after it retired).
fn worker_pid(pong: &Value) -> Option<u32> {
    pong["gpu"]["worker_pid"]
        .as_u64()
        .map(|pid| u32::try_from(pid).expect("renderer pid"))
}

/// A plain ping reports the latest renderer pid, or null; it never invents one.
fn plain_worker_pid(client: &SessionClient) -> Option<u32> {
    let pong = call(client, "session.ping", json!({}));
    assert!(
        pong["gpu"].get("worker_pid").is_some(),
        "session.ping has no gpu.worker_pid: {pong}"
    );
    worker_pid(&pong)
}

/// Start (or reuse) the session's GPU renderer child and return its pid.
fn init_renderer(client: &SessionClient) -> (Value, u32) {
    let pong = call(client, "session.ping", json!({"init_gpu": true}));
    assert_eq!(pong["gpu"]["enabled"], true, "no GPU renderer: {pong}");
    assert_ne!(
        pong["gpu"]["backend"], "lazy",
        "init_gpu did not start a renderer: {pong}"
    );
    let pid =
        worker_pid(&pong).unwrap_or_else(|| panic!("init_gpu returned no gpu.worker_pid: {pong}"));
    assert!(
        ba_supervisor::vram::process_vram_mib().is_none() || pong["gpu"]["vram_mib"].is_u64(),
        "init_gpu returned no vram_mib: {pong}"
    );
    (pong, pid)
}

/// The session authors on the CPU; the GPU worker is only its renderer child.
fn assert_cpu_author(info: &Value) {
    assert_eq!(
        info["gpu"]["authoring_enabled"], false,
        "the authoring process is not CPU: {info}"
    );
}

/// The editor never holds the GPU, not even while its renderer child renders.
fn assert_editor_has_no_gpu(pid: u32) {
    if let Some(usage) = ba_supervisor::vram::process_vram_mib() {
        assert_eq!(
            usage.get(&pid).copied().unwrap_or(0),
            0,
            "the CPU author {pid} holds VRAM: {usage:?}"
        );
    }
    common::assert_gpu_free(pid);
}

/// The renderer child owns a GPU context, so the driver attributes VRAM to its pid.
fn assert_renderer_memory(pid: u32) {
    if ba_supervisor::vram::process_vram_mib().is_some() {
        wait_for(
            "the renderer to allocate VRAM",
            Duration::from_secs(30),
            || {
                ba_supervisor::vram::process_vram_mib()
                    .is_some_and(|usage| usage.get(&pid).copied().unwrap_or_default() > 0)
            },
        );
    }
}

/// The pids published in the prefix's residency slot files (empty when every slot is free).
fn residency_state_pids(root: &Path) -> Vec<u32> {
    let dir = ba_supervisor::residency::residency_dir(&slot_prefix(root));
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut pids = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("");
        if !(name.starts_with("slot-") && name.ends_with(".state")) {
            continue;
        }
        let Ok(raw) = std::fs::read(&path) else {
            continue;
        };
        let Ok(state) = serde_json::from_slice::<Value>(&raw) else {
            continue;
        };
        if let Some(pid) = state["pid"].as_u64() {
            pids.push(u32::try_from(pid).expect("slot pid"));
        }
    }
    pids
}

fn wait_for(what: &str, timeout: Duration, mut done: impl FnMut() -> bool) {
    let deadline = Instant::now() + timeout;
    while !done() {
        assert!(Instant::now() < deadline, "{what} within {timeout:?}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn log_tail(manager: &SessionManager, name: &str) -> String {
    let log = std::fs::read_to_string(manager.log_path(name).unwrap()).unwrap_or_default();
    log.lines()
        .rev()
        .take(20)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect::<Vec<_>>()
        .join("\n")
}

fn log_contains(manager: &SessionManager, name: &str, needle: &str) -> bool {
    std::fs::read_to_string(manager.log_path(name).unwrap())
        .unwrap_or_default()
        .contains(needle)
}

/// The session's worker exited on its own (a clean exit drops the record before the life lock).
fn wait_until_clean_exit(manager: &SessionManager, name: &str) {
    wait_for(
        &format!("{name} to exit on its own"),
        Duration::from_secs(90),
        || manager.liveness(name).unwrap().pid().is_none() && manager.read_record(name).is_none(),
    );
}

/// The idle worker committed a checkpoint and exited; a parked worker keeps no record.
fn wait_until_parked(manager: &SessionManager, name: &str) {
    wait_for(&format!("{name} to park"), Duration::from_secs(90), || {
        manager.liveness(name).unwrap().pid().is_none()
    });
    assert!(
        manager.read_record(name).is_none(),
        "the parked worker kept its record"
    );
    assert!(
        ba_supervisor::parking::is_parked(&manager.runtime_root, name).unwrap(),
        "{name} left no parked checkpoint:\n{}",
        log_tail(manager, name)
    );
}

fn open(manager: &SessionManager, name: &str) -> SessionClient {
    manager
        .ensure_running(name)
        .unwrap_or_else(|e| panic!("open {name}: {e}\n{}", log_tail(manager, name)))
}

fn job_state(client: &SessionClient, job_id: &str) -> Value {
    call(client, "job.status", json!({"job_id": job_id}))
}

/// A real EEVEE render: EEVEE is GPU-only, so the call must reach a renderer child.
fn render_eevee(client: &SessionClient, path: &Path) -> Value {
    let rendered = call(
        client,
        "render.frame",
        json!({
            "engine": "BLENDER_EEVEE",
            "samples": 1,
            "width": 64,
            "height": 36,
            "path": path.display().to_string(),
        }),
    );
    assert!(
        path.is_file(),
        "render.frame wrote no image at {}",
        path.display()
    );
    rendered
}

/// A terminal job's whole retained event tail, exactly what job.wait streams from this process:
/// a parked worker must replay the same frames.
fn job_events(client: &SessionClient, job_id: &str) -> Vec<Value> {
    let mut stream = client.open_stream().expect("connect for job.wait");
    let request = Request::new(
        "job.wait",
        json!({"job_id": job_id, "stream_progress": true, "timeout_ms": 60_000}),
    )
    .with_id("events")
    .with_token(client.token());
    write_frame(&mut stream, &request).expect("send job.wait");
    let mut events = Vec::new();
    let response = Response::read(&mut stream, &mut |frame| events.push(frame))
        .expect("read the job.wait stream")
        .expect("job.wait answered");
    assert!(response.ok, "job.wait failed: {:?}", response.error);
    events
}

fn wait_until_state(client: &SessionClient, job_id: &str, wanted: &str) {
    wait_for("the job state", Duration::from_secs(30), || {
        job_state(client, job_id)["state"].as_str() == Some(wanted)
    });
}

fn has_snapshot(info: &Value, name: &str) -> bool {
    info["snapshots"]
        .as_array()
        .is_some_and(|rows| rows.iter().any(|row| row["name"].as_str() == Some(name)))
}

/// A cube at 1.25 and a camera: enough for a CPU render and a visible park round trip.
const BUILD: &str = r#"
const sc = C.scene;
bpy.ops.mesh.primitive_cube_add({size: 1});
const obj = C.active_object;
obj.name = 'ParkedCube';
obj.location = [1.25, -0.5, 2.75];
const cam = bpy.data.objects.new('ParkCam', bpy.data.cameras.new('ParkCam'));
sc.collection.objects.link(cam);
cam.location = [4, -6, 3];
cam.rotation_euler = [1.1, 0, 0.55];
sc.camera = cam;
sc.frame_start = 1;
sc.frame_end = 60;
sc.frame_set(37);
return {x: obj.location[0], frame: sc.frame_current};
"#;

const MOVE: &str = r#"
const obj = bpy.data.objects.get('ParkedCube');
obj.location = [2.5, -0.25, 1.0];
C.scene.frame_set(37);
return {x: obj.location[0]};
"#;

const PROBE: &str = r#"
const obj = bpy.data.objects.get('ParkedCube');
return {
  object: !!obj,
  x: obj ? obj.location[0] : null,
  frame: C.scene.frame_current,
  filepath: bpy.data.filepath,
};
"#;

const SETUP: &str = r#"
const sc = C.scene;
bpy.ops.mesh.primitive_cube_add({size: 1});
const obj = C.active_object;
obj.name = 'ParkedCube';
obj.location = [1.25, -0.5, 2.75];
obj.color=[1,0,0,1];
const cam_data = bpy.data.cameras.new('ParkCam');
const cam = bpy.data.objects.new('ParkCam', cam_data);
sc.collection.objects.link(cam);
cam.location = [4, -6, 3];
cam.rotation_euler = [1.1, 0, 0.55];
sc.camera = cam;
sc.render.engine = 'BLENDER_EEVEE';
sc.frame_start = 1;
sc.frame_end = 60;
sc.frame_set(37);
const img = bpy.data.images.load(__PNG__);
img.name = 'PackedRel';
img.pack();
img.filepath = '//textures/relative-packed.png';
const px = new Float32Array(img.pixels.length);
img.pixels.foreach_get(px);
let sum = 0;
let hash = 0;
for (let i = 0; i < px.length; i++) {
  sum += px[i];
  hash = (hash * 16777619 + Math.round(px[i] * 255)) | 0;
}
return {
  filepath: bpy.data.filepath,
  packed: img.packed_file ? img.packed_file.size : -1,
  path: img.filepath,
  sum: Math.round(sum * 1000) / 1000,
  hash,
};
"#;

const EDIT: &str = r#"
const obj = bpy.data.objects.get('ParkedCube');
obj.location = [2.5, -0.25, 1.0];
obj.color=[0,1,0,1];
C.scene.frame_set(37);
return {x: obj.location[0], marker: (obj.color[1]===1?'edited':'kept'), frame: C.scene.frame_current};
"#;

const CHECK: &str = r#"
const obj = bpy.data.objects.get('ParkedCube');
const img = bpy.data.images.get('PackedRel');
let sum = -1;
let hash = 0;
let packed = -1;
let path = null;
if (img) {
  packed = img.packed_file ? img.packed_file.size : -1;
  path = img.filepath;
  const px = new Float32Array(img.pixels.length);
  img.pixels.foreach_get(px);
  sum = 0;
  for (let i = 0; i < px.length; i++) {
    sum += px[i];
    hash = (hash * 16777619 + Math.round(px[i] * 255)) | 0;
  }
  sum = Math.round(sum * 1000) / 1000;
}
return {
  object: !!obj,
  x: obj ? obj.location[0] : null,
  marker: obj ? (obj.color[1]===1?'edited':'kept') : null,
  frame: C.scene.frame_current,
  filepath: bpy.data.filepath,
  packed,
  path,
  sum,
  hash,
};
"#;

#[test]
fn config_file_sets_three_residents_four_gib_and_one_day() {
    assert_eq!(DEFAULT_MAX_GPU_SESSIONS, 3);
    assert_eq!(DEFAULT_MAX_PARKED_BYTES, 4 * GIB);
    assert_eq!(DEFAULT_PARKED_TTL_SECS, 24 * 60 * 60);
    assert!(HOST_POLICY_KEYS.contains(&"max_gpu_sessions"));

    let tmp = Tmp::new("config");
    let path = tmp.0.join("config.json");
    std::fs::write(
        &path,
        json!({
            "max_gpu_sessions": 3,
            "max_parked_bytes": 4 * GIB,
            "parked_ttl_secs": 24 * 60 * 60,
        })
        .to_string(),
    )
    .unwrap();
    let config = BaConfig::load_file(&path).expect("host policy file");
    assert_eq!(config.max_gpu_sessions, 3);
    assert_eq!(config.max_parked_bytes, 4 * GIB);
    assert_eq!(config.parked_ttl_secs, 24 * 60 * 60);
    config.validate_host_policy().expect("valid host policy");

    let mut zero = config.clone();
    zero.max_gpu_sessions = 0;
    assert!(zero.validate_host_policy().is_err());
    let mut too_many = config.clone();
    too_many.max_gpu_sessions = 65;
    assert!(too_many.validate_host_policy().is_err());
    let mut too_big = config.clone();
    too_big.max_parked_bytes = (1u64 << 40) + 1;
    assert!(too_big.validate_host_policy().is_err());
    let mut too_long = config;
    too_long.parked_ttl_secs = 7 * 24 * 60 * 60 + 1;
    assert!(too_long.validate_host_policy().is_err());
}

/// A refused park must fall through to the idle exit: with parking disabled, an idle worker
/// still ends (releasing Blender and its slot) instead of being pinned by the refusal.
#[test]
fn a_refused_park_still_ends_an_idle_worker_and_frees_its_slot() {
    let tmp = Tmp::new("refused-park");
    let root = tmp.0.clone();
    let manager = manager_with(&root, false, 1, IDLE, 0);
    let _cleanup = Cleanup(manager.clone());

    let a = open(&manager, NAMES[0]);
    script(&a, BUILD);
    wait_until_clean_exit(&manager, NAMES[0]);
    assert!(
        log_contains(&manager, NAMES[0], "parking refused"),
        "the idle worker did not try to park:\n{}",
        log_tail(&manager, NAMES[0])
    );
    assert!(
        log_contains(&manager, NAMES[0], "max_parked_bytes = 0"),
        "the refusal was not the disabled budget:\n{}",
        log_tail(&manager, NAMES[0])
    );
    assert!(
        !ba_supervisor::parking::is_parked(&manager.runtime_root, NAMES[0]).unwrap(),
        "a refused park left a checkpoint"
    );

    // The one slot the exited worker held is free: the next session takes it and answers.
    let b = open(&manager, NAMES[1]);
    assert_eq!(call(&b, "session.info", json!({}))["session_id"], NAMES[1]);
}

/// An auto-named render writes its primary output in scratch, which cannot follow a checkpoint.
/// That refusal must not pin the worker either: it exits on idle and frees its slot.
#[test]
fn a_render_then_idle_ends_the_worker_instead_of_pinning_it() {
    let tmp = Tmp::new("render-idle");
    let root = tmp.0.clone();
    let manager = manager_with(&root, false, 1, IDLE, 4 * GIB);
    let _cleanup = Cleanup(manager.clone());

    let a = open(&manager, NAMES[0]);
    script(&a, BUILD);
    // GPU-free Cycles already renders on the CPU; the auto-named output and its preview land in
    // the session's scratch dir.
    let rendered = call(
        &a,
        "render.frame",
        json!({"engine": "CYCLES", "samples": 1, "width": 64, "height": 36}),
    );
    let path = rendered["path"]
        .as_str()
        .unwrap_or_else(|| panic!("render.frame wrote no image: {rendered}"));
    assert!(Path::new(path).is_file(), "{path} is not a file");

    wait_until_clean_exit(&manager, NAMES[0]);
    assert!(
        log_contains(&manager, NAMES[0], "parking refused"),
        "the idle worker did not try to park:\n{}",
        log_tail(&manager, NAMES[0])
    );
    assert!(
        log_contains(
            &manager,
            NAMES[0],
            "live session scratch output cannot be relocated"
        ),
        "the refusal was not the render's scratch output:\n{}",
        log_tail(&manager, NAMES[0])
    );
    assert!(
        !ba_supervisor::parking::is_parked(&manager.runtime_root, NAMES[0]).unwrap(),
        "a refused park left a checkpoint"
    );

    let b = open(&manager, NAMES[1]);
    assert_eq!(call(&b, "session.info", json!({}))["session_id"], NAMES[1]);
}

/// A snapshot named "scene" is not the checkpoint's own scene file: it must survive the park and
/// come back as the snapshot it was, with the command count and current snapshot intact.
#[test]
fn a_snapshot_named_scene_round_trips_a_park() {
    let tmp = Tmp::new("named-scene");
    let root = tmp.0.clone();
    let manager = manager_with(&root, false, 1, IDLE, 4 * GIB);
    let _cleanup = Cleanup(manager.clone());

    let a = open(&manager, NAMES[0]);
    script(&a, BUILD);
    let saved = call(&a, "snapshot.save", json!({"name": "scene"}));
    assert_eq!(saved["name"], "scene");
    script(&a, MOVE);
    let before = call(&a, "session.info", json!({"digest": true}));
    assert_eq!(before["dirty"], true);
    assert_eq!(before["current_snapshot"], "scene");
    assert!(has_snapshot(&before, "scene"), "{before}");
    let count = before["command_count"].as_u64().expect("command_count");

    wait_until_parked(&manager, NAMES[0]);

    let a2 = open(&manager, NAMES[0]);
    let after = call(&a2, "session.info", json!({"digest": true}));
    assert_eq!(after["dirty"], true, "unsaved edits lost: {after}");
    assert_eq!(
        after["current_snapshot"], "scene",
        "the current snapshot was lost: {after}"
    );
    assert!(has_snapshot(&after, "scene"), "snapshots lost: {after}");
    assert_eq!(
        after["command_count"],
        count + 1,
        "the wake ran more than the one command that woke it"
    );
    let live = script(&a2, PROBE);
    assert_eq!(live["object"], true, "object lost: {live}");
    assert_eq!(live["x"], 2.5, "the checkpoint did not restore: {live}");

    // Neither the snapshot nor the restore look at the live scene: "scene" is the saved one.
    call(&a2, "snapshot.restore", json!({"name": "scene"}));
    let rewound = script(&a2, PROBE);
    assert_eq!(
        rewound["object"], true,
        "the snapshot lost the object: {rewound}"
    );
    assert_eq!(
        rewound["x"], 1.25,
        "snapshot 'scene' restored the live scene, not the saved one: {rewound}"
    );
}

/// A worker woken from a checkpoint that then crashes must recover through the crash snapshot
/// path: the wake leaves no fallback manifest to brick the session.
#[test]
fn a_wake_killed_after_restore_recovers_the_crash_snapshot() {
    let tmp = Tmp::new("post-wake-kill");
    let root = tmp.0.clone();
    let manager = manager_with(&root, false, 1, IDLE, 4 * GIB);
    let _cleanup = Cleanup(manager.clone());

    let a = open(&manager, NAMES[0]);
    script(&a, BUILD);
    script(&a, MOVE);
    call(&a, "snapshot.save", json!({"name": "after-edit"}));
    wait_until_parked(&manager, NAMES[0]);

    let a2 = open(&manager, NAMES[0]);
    let live = script(&a2, PROBE);
    assert_eq!(live["x"], 2.5, "{live}");
    let pid = daemon_pid(&manager, NAMES[0]);
    let lock = manager.life_lock_path(NAMES[0]).unwrap();
    assert!(matches!(
        ba_supervisor::signal(&lock, ba_supervisor::liveness::KILL).expect("kill the worker"),
        ba_supervisor::Signalled::Sent(holder) if holder.pid == pid
    ));
    wait_for(
        "the killed worker to release its life lock",
        Duration::from_secs(30),
        || !manager.liveness(NAMES[0]).unwrap().is_alive(),
    );

    // The next call adopts the newest snapshot the crashed worker saved and runs in it.
    let recovered = manager
        .call(NAMES[0], "script.run", json!({"code": PROBE}))
        .unwrap_or_else(|e| {
            panic!(
                "recovery after the crash: {e}\n{}",
                log_tail(&manager, NAMES[0])
            )
        });
    assert_eq!(recovered["_recovered"], true, "{recovered}");
    let recovery = &recovered["_recovery"];
    assert_eq!(recovery["cause"], "stale_state", "{recovery}");
    assert!(
        recovery["restored_snapshot"].is_string(),
        "the crash snapshot was not restored: {recovery}"
    );
    assert_ne!(recovery["new_pid"], json!(pid), "{recovery}");
    let probed = &recovered["result"];
    assert_eq!(
        probed["object"], true,
        "the crash snapshot lost the object: {recovered}"
    );
    assert_eq!(
        probed["x"], 2.5,
        "the crash snapshot is not the saved scene: {recovered}"
    );
}

/// A wake killed while it waits for a checkpoint lock: the life lock is the claim, so the death
/// releases it and the parked checkpoint stays retryable.
#[test]
fn a_wake_killed_before_consuming_the_scene_still_restores() {
    let tmp = Tmp::new("mid-rehydrate");
    let root = tmp.0.clone();
    let manager = manager_with(&root, false, 1, IDLE, 4 * GIB);
    let _cleanup = Cleanup(manager.clone());

    let a = open(&manager, NAMES[0]);
    script(&a, BUILD);
    script(&a, MOVE);
    call(&a, "snapshot.save", json!({"name": "keep"}));
    let before = call(&a, "session.info", json!({"digest": true}));
    let count = before["command_count"].as_u64().expect("command_count");
    wait_until_parked(&manager, NAMES[0]);

    // Hold the generation lock across the attempted load. The worker
    // owns its life lock, but cannot consume the parked scene.
    let held = ba_supervisor::FileLock::acquire(
        &manager.locks_dir.join(format!("parking/{}.lock", NAMES[0])),
    )
    .unwrap();
    let starter = manager.clone();
    let handle = std::thread::spawn(move || starter.call(NAMES[0], "session.info", json!({})));
    let waiting = {
        let mut pid = None;
        wait_for(
            "the woken worker to hold its life lock",
            Duration::from_secs(30),
            || {
                pid = manager.liveness(NAMES[0]).ok().and_then(|l| l.pid());
                pid.is_some()
            },
        );
        pid.expect("a waiting worker")
    };
    let lock = manager.life_lock_path(NAMES[0]).unwrap();
    assert!(matches!(
        ba_supervisor::signal(&lock, ba_supervisor::liveness::KILL).expect("kill the waiting worker"),
        ba_supervisor::Signalled::Sent(holder) if holder.pid == waiting
    ));
    let outcome = handle.join().expect("wake thread");
    assert!(
        outcome.is_err(),
        "a killed wake answered instead of failing: {outcome:?}"
    );
    wait_for(
        "the killed waiter's life lock",
        Duration::from_secs(30),
        || !manager.liveness(NAMES[0]).unwrap().is_alive(),
    );
    drop(held);

    // The verified checkpoint was never consumed: the same wake works and restores it exactly.
    let a2 = open(&manager, NAMES[0]);
    let after = call(&a2, "session.info", json!({"digest": true}));
    assert_eq!(after["dirty"], true, "unsaved edits lost: {after}");
    assert_eq!(
        after["command_count"],
        count + 1,
        "the interrupted wake ran work: {after}"
    );
    assert!(has_snapshot(&after, "keep"), "snapshots lost: {after}");
    let probed = script(&a2, PROBE);
    assert_eq!(probed["object"], true, "object lost: {probed}");
    assert_eq!(
        probed["x"], 2.5,
        "the retried wake did not restore: {probed}"
    );
    assert!(
        !ba_supervisor::parking::is_parked(&manager.runtime_root, NAMES[0]).unwrap(),
        "the retried wake left the session parked"
    );
}

#[test]
#[ignore = "needs a real GPU; cargo test -p ba-daemon --test parking -- --ignored"]
fn five_sessions_share_two_gpu_residents_and_restore_the_parked_exactly() {
    exercise_gpu_authoring()
}
#[test]
fn idle_checkpoint_restores_packed_edits_jobs_and_snapshots() {
    let tmp = Tmp::new("gpu");
    let root = tmp.0.clone();
    let manager = manager_with(&root, false, K, IDLE, 4 * GIB);
    let _cleanup = Cleanup(manager.clone());

    let png = root.join("assets").join("source.png");
    std::fs::create_dir_all(png.parent().unwrap()).unwrap();
    RgbaImage::from_fn(8, 8, |x, y| {
        Rgba([
            (x * 31 + 7) as u8,
            (y * 17 + 11) as u8,
            ((x + y) * 13 + 3) as u8,
            255,
        ])
    })
    .save(&png)
    .unwrap();
    let png_literal = serde_json::to_string(&png.display().to_string()).unwrap();

    let a = open(&manager, NAMES[0]);
    let submitted = call(
        &a,
        "daemon.selftest",
        json!({"steps":300,"step_ms":1,"background":true}),
    );
    let terminal_id = submitted["job_id"].as_str().unwrap();
    wait_until_state(&a, terminal_id, "succeeded");
    // The whole live tail, not a stub: a parked worker must give the same frames back.
    let events_before = job_events(&a, terminal_id);
    assert!(
        events_before.len() > 32,
        "the live event tail is a stub: {}",
        events_before.len()
    );
    let made = script(&a, &SETUP.replace("__PNG__", &png_literal));

    assert_eq!(made["filepath"], "");
    assert!(
        made["packed"].as_u64().unwrap_or(0) > 0,
        "the image did not pack: {made}"
    );
    // Only the packed bytes may carry the image from here on.
    std::fs::remove_file(&png).unwrap();
    let packed_sum = made["sum"].as_f64().expect("image pixel sum");

    let saved = call(
        &a,
        "snapshot.save",
        json!({"name": "before-move", "note": "parking fidelity"}),
    );
    assert_eq!(saved["name"], "before-move");
    let edited = script(&a, EDIT);
    assert_eq!(edited["x"], 2.5);
    assert_eq!(edited["marker"], "edited");

    let pid_a = daemon_pid(&manager, NAMES[0]);
    // session.info reports the count *before* its own successful dispatch
    // is recorded. Keep it the last actor command on A before parking.
    let before = call(&a, "session.info", json!({"digest": true}));
    assert_eq!(before["dirty"], true);
    assert_eq!(before["filepath"], "");
    assert!(has_snapshot(&before, "before-move"), "{before}");
    assert!(
        before["digest"]["scene"].is_string(),
        "session.info returned no scene digest: {before}"
    );
    let digest = before["digest"].clone();
    let count = before["command_count"].as_u64().expect("command_count");
    wait_until_parked(&manager, NAMES[0]);
    let mut offline_events = Vec::new();
    let done = ba_supervisor::parking::job_streaming(
        &manager.runtime_root,
        NAMES[0],
        "job.wait",
        &json!({"job_id":terminal_id,"stream_progress":true}),
        &mut |event| offline_events.push(event),
    )
    .unwrap();
    assert_eq!(done["result"]["steps"], 300);
    assert_eq!(offline_events.len(), events_before.len());
    for (replayed, live) in offline_events.iter().zip(&events_before) {
        assert_eq!(replayed, live, "offline event changed");
    }
    assert!(
        !manager.liveness(NAMES[0]).unwrap().is_alive(),
        "result retrieval woke a worker"
    );
    // A CPU editor restores the exact unsaved checkpoint on first use.
    let after = manager
        .call(NAMES[0], "session.info", json!({"digest":true}))
        .unwrap();
    let a2 = open(&manager, NAMES[0]);
    assert_eq!(after["session_id"], NAMES[0]);
    assert_eq!(job_state(&a2, terminal_id)["state"], "succeeded");
    assert_eq!(after["dirty"], true, "unsaved edits lost: {after}");
    assert_eq!(after["filepath"], "", "an unsaved scene got a source path");
    assert_eq!(after["digest"], digest, "the restored scene differs");
    eprintln!(
        "park-a session.info: baseline {count}, wake {} (pid {pid_a} -> {})",
        after["command_count"], after["pid"]
    );
    assert_ne!(after["pid"], json!(pid_a));
    assert_eq!(
        after["command_count"],
        count + 1,
        "the wake ran more than the one command that woke it"
    );
    assert!(
        has_snapshot(&after, "before-move"),
        "snapshots lost: {after}"
    );
    // The restored worker replays the same full job event tail as the one that parked.
    let events_after = job_events(&a2, terminal_id);
    assert_eq!(
        events_after, events_before,
        "a parked worker replayed a different job event tail"
    );

    let checked = script(&a2, CHECK);
    assert_eq!(checked["object"], true, "object lost: {checked}");
    assert_eq!(checked["x"], 2.5, "unsaved edit lost: {checked}");
    assert_eq!(checked["marker"], "edited");
    assert_eq!(checked["frame"], 37);

    assert_eq!(checked["filepath"], "");
    assert_eq!(
        checked["path"].as_str().map(|s| s.replace('\\', "/")),
        Some("//textures/relative-packed.png".to_string()),
        "the packed image's relative path changed: {checked}"
    );
    assert!(
        checked["packed"].as_u64().unwrap_or(0) > 0,
        "the packed image lost its payload: {checked}"
    );
    let restored_sum = checked["sum"].as_f64().expect("restored pixel sum");
    assert!(
        (restored_sum - packed_sum).abs() < 1e-6,
        "packed pixels changed: {packed_sum} -> {restored_sum}"
    );
    assert_eq!(
        checked["hash"], made["hash"],
        "packed pixel content changed"
    );

    let restored = call(&a2, "snapshot.restore", json!({"name": "before-move"}));
    assert_eq!(restored["name"], "before-move");
    let rewound = script(&a2, CHECK);
    assert_eq!(
        rewound["x"], 1.25,
        "snapshot restore did not rewind: {rewound}"
    );
    assert_eq!(rewound["marker"], "kept");
}

/// Five CPU authors, two GPU renderers: every author edits, renders rotate the renderers, an
/// evicted renderer leaves the authors and their documents untouched, and a warm edit keeps its
/// renderer. No author is ever parked or killed.
fn exercise_gpu_authoring() {
    let tmp = Tmp::new("gpu-authoring");
    let m = manager(&tmp.0, true);
    let _cleanup = Cleanup(m.clone());
    let clients: Vec<_> = NAMES.iter().map(|id| open(&m, id)).collect();
    let editors = live_pids(&m);
    assert_eq!(editors.len(), 5);
    for (i, c) in clients.iter().enumerate() {
        assert_cpu_author(&call(c, "session.info", json!({})));
        assert_eq!(plain_worker_pid(c), None);
        assert_editor_has_no_gpu(editors[i]);
        script(c, BUILD);
        call(c, "snapshot.save", json!({"name":"original"}));
    }
    assert!(residency_state_pids(&tmp.0).is_empty());
    let mut workers = Vec::new();
    let mut previews = Vec::new();
    for (i, c) in clients.iter().enumerate() {
        let base = render_eevee(c, &tmp.0.join(format!("{i}.png")));
        let pid = plain_worker_pid(c).unwrap();
        assert!(!editors.contains(&pid));
        assert_renderer_memory(pid);
        assert_eq!(
            call(c, "session.info", json!({}))["gpu"]["mirror"]["changed_ids"],
            Value::Null
        );
        let preview = PathBuf::from(base["preview"]["path"].as_str().unwrap());
        previews.push((preview.clone(), std::fs::read(preview).unwrap()));
        script(c, "D.objects.get('ParkedCube').location.x=2.5; return 1");
        let edited = render_eevee(c, &tmp.0.join(format!("{i}-edited.png")));
        assert_eq!(
            call(c, "session.info", json!({}))["gpu"]["mirror"]["changed_ids"],
            1,
            "{edited}"
        );
        assert_eq!(plain_worker_pid(c), Some(pid));
        if i >= 2 {
            wait_for("oldest idle lane retired", Duration::from_secs(10), || {
                process_gone(workers[i - 2])
            });
            assert!(!process_gone(workers[i - 1]));
        }
        workers.push(pid);
        assert_eq!(residency_state_pids(&tmp.0).len(), workers.len().min(2));
        assert_eq!(live_pids(&m), editors);
    }
    // An integral frame transition is incremental on a warm lane.
    let last = clients.last().unwrap();
    script(last, "C.scene.frame_set(12); return 1");
    let stepped = render_eevee(last, &tmp.0.join("stepped.png"));
    assert_eq!(stepped["frame"], 12);
    assert_eq!(
        call(last, "session.info", json!({}))["gpu"]["mirror"]["changed_ids"],
        1
    );
    assert_eq!(plain_worker_pid(last), workers.last().copied());

    // Keep a distinct negative case: an unsupported global setting
    // still requires a fresh base, even on that same renderer.
    script(last, "C.scene.render.film_transparent=true;return true");
    let full = render_eevee(last, &tmp.0.join("global.png"));
    assert_eq!(
        call(last, "session.info", json!({}))["gpu"]["mirror"]["changed_ids"],
        Value::Null
    );
    assert_eq!(full["frame"], 12);
    for (i, c) in clients.iter().enumerate() {
        assert_editor_has_no_gpu(editors[i]);
        assert_eq!(script(c, PROBE)["x"], 2.5);
        assert_eq!(std::fs::read(&previews[i].0).unwrap(), previews[i].1);
        call(c, "snapshot.restore", json!({"name":"original"}));
        assert_eq!(script(c, PROBE)["x"], 1.25);
        m.stop(NAMES[i]).unwrap();
    }
    wait_for(
        "all five editors and their lanes exited",
        Duration::from_secs(20),
        || workers.iter().chain(&editors).all(|p| process_gone(*p)),
    );
    assert!(residency_state_pids(&tmp.0).is_empty());
}

/// Block the real commit just before publication. A simultaneous client must
/// receive PARKING, join the old worker's handoff, and apply its edit once.
#[test]
fn a_request_during_checkpoint_joins_the_handoff_and_edits_once() {
    use ba_mcp::{RpcClient, SessionClientOptions};
    let tmp = Tmp::new("racing-edit");
    let manager = manager_with(&tmp.0, false, 1, 2, 4 * GIB);
    let _cleanup = Cleanup(manager.clone());
    let id = NAMES[0];
    let live = open(&manager, id);
    script(&live, BUILD);
    let budget =
        ba_supervisor::FileLock::acquire(&manager.locks_dir.join("parking/.budget.lock")).unwrap();
    wait_for("worker to close admission", Duration::from_secs(30), || {
        live.ping().is_ok_and(|pong| pong["parking"] == true)
    });
    let (tx, rx) = std::sync::mpsc::channel();
    let root = manager.runtime_root.clone();
    let edit = std::thread::spawn(move || {
        let mut client = ba_mcp::SessionClient::new(SessionClientOptions {
            session_id: id.into(),
            runtime_dir: Some(root),
            respect_env: true,
            daemon_bin: Some(common::daemon_bin()),
            ..Default::default()
        });
        let code = "const o=D.objects.get('ParkedCube'); o.location.x += 1; return o.location.x;";
        client.call_streaming("script.run", json!({"code":code}), &mut |event| {
            if event["stage"] == "parking" {
                tx.send(()).unwrap();
            }
        })
    });
    rx.recv_timeout(Duration::from_secs(20))
        .expect("client joined the handoff");
    // Force old-generation cleanup to fail *after* the rename. Serving
    // the queued edit on the original worker would strand a stale manifest.
    let checkpoints = manager
        .runtime_root
        .join("sessions/logical")
        .join(id)
        .join("checkpoints");
    std::fs::create_dir_all(&checkpoints).unwrap();
    std::fs::write(checkpoints.join("stray"), b"not a directory").unwrap();
    let old_pid = daemon_pid(&manager, id);
    drop(budget);
    let result = edit.join().unwrap().unwrap();
    assert_eq!(result["result"], 2.25, "{result}");
    assert_ne!(daemon_pid(&manager, id), old_pid);
    assert!(
        log_contains(&manager, id, "committed; cleanup"),
        "{}",
        log_tail(&manager, id)
    );
    assert!(!log_contains(&manager, id, "parking refused"));
    assert!(!ba_supervisor::parking::is_parked(&manager.runtime_root, id).unwrap());
    assert_eq!(
        ba_supervisor::parking::usage(&manager.runtime_root, &manager.config)
            .unwrap()
            .bytes,
        0
    );
}

/// A refusal is a temporary pin, never a permanent reservation. The author keeps authoring on
/// the CPU; the GPU context belongs to its renderer child, and both are gone after idle expiry.
#[test]
#[ignore = "requires a GPU and an isolated hardware permit"]
fn refused_idle_park_frees_the_gpu_context() {
    let tmp = Tmp::new("gpu-expiry");
    let manager = manager_with(&tmp.0, true, 1, 3, 0);
    let _cleanup = Cleanup(manager.clone());
    let id = NAMES[0];
    let worker = open(&manager, id);
    let editor = daemon_pid(&manager, id);
    let info = call(&worker, "session.info", json!({}));
    assert_cpu_author(&info);
    assert_editor_has_no_gpu(editor);

    let (ping, renderer) = init_renderer(&worker);
    assert_eq!(ping["gpu"]["enabled"], true, "{ping}");
    assert_ne!(
        renderer, editor,
        "the CPU author and the GPU renderer are one process"
    );
    assert_renderer_memory(renderer);
    assert_eq!(plain_worker_pid(&worker), Some(renderer));
    assert_editor_has_no_gpu(editor);
    let measured = ba_supervisor::vram::process_vram_mib()
        .map(|usage| usage.get(&renderer).copied().unwrap_or(0));
    if let Some(mib) = measured {
        assert!(mib > 0);
        eprintln!("refused park renderer {renderer} before idle expiry: {mib} MiB");
    }

    wait_until_clean_exit(&manager, id);
    assert!(log_contains(&manager, id, "parking refused"));
    wait_for(
        "the expired author to exit",
        Duration::from_secs(15),
        || process_gone(editor),
    );
    wait_for(
        "the renderer to exit with its author",
        Duration::from_secs(15),
        || process_gone(renderer),
    );
    if measured.is_some() {
        wait_for(
            "the driver to release the refused renderer",
            Duration::from_secs(15),
            || {
                ba_supervisor::vram::process_vram_mib()
                    .is_some_and(|usage| usage.get(&renderer).copied().unwrap_or(0) == 0)
            },
        );
        eprintln!("refused park renderer {renderer} after idle expiry: 0 MiB");
    }
    for pid in [editor, renderer] {
        assert!(process_gone(pid), "pid {pid} kept running");
        assert!(
            ba_test_support::gpu_devices_open(pid).is_err(),
            "pid {pid} still holds GPU device nodes"
        );
    }
    let _free = Permit::acquire_until(1, &slot_prefix(&tmp.0), Instant::now())
        .expect("only slot is reusable");
}

/// Inspect the actual MCP image block, including the offline and rehydrated
/// paths. A stale path used to give the caller text without an image.
#[test]
fn retained_job_preview_survives_parking_and_wake() {
    let tmp = Tmp::new("preview");
    let manager = manager_with(&tmp.0, false, 1, IDLE, 4 * GIB);
    let _cleanup = Cleanup(manager.clone());
    let name = NAMES[0];
    let client = open(&manager, name);
    script(&client, BUILD);
    let job = call(
        &client,
        "render.frame",
        json!({"engine":"CYCLES","samples":1,"width":64,"height":36,"path":tmp.0.join("frame.png"),"background":true}),
    );
    let args = json!({"job_id":job["job_id"],"timeout_ms":60000});
    let live = call(&client, "job.wait", args.clone());
    let path = Path::new(
        live["result"]["preview"]["path"]
            .as_str()
            .unwrap_or_else(|| panic!("{live}")),
    );
    assert!(path.starts_with(manager.scratch()), "{}", path.display());
    let image = |view: &Value| {
        let spec = ba_spec::SpecRegistry::find_command("job.wait").unwrap();
        let result = ba_mcp::result::modern_result(&spec, view, name);
        let image = &result["content"][1];
        assert_eq!(image["type"], "image", "{result}");
        assert!(image["data"].as_str().is_some_and(|data| !data.is_empty()));
        image.clone()
    };
    let expected = image(&live);
    for _ in 0..2 {
        wait_until_parked(&manager, name);
        assert!(!path.exists());
        let offline = ba_supervisor::parking::job_streaming(
            &manager.runtime_root,
            name,
            "job.wait",
            &args,
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(image(&offline), expected);
        let woken = open(&manager, name);
        assert_eq!(image(&call(&woken, "job.wait", args.clone())), expected);
    }
}

#[test]
fn upgrade_only_parks_clean_idle_matching_generation() {
    let root = Tmp::new("clean-upgrade");
    let cleanup = Cleanup(manager(&root.0, false));
    let mgr = &cleanup.0;
    let name = NAMES[0];
    let client = open(mgr, name);
    let info = call(&client, "session.info", json!({}));
    let params = json!({"build":info["build"]["commit"],"target":info["build"]["commit"],"session":name,"pid":info["pid"]});
    let mut wrong = params.clone();
    wrong["pid"] = json!(0);
    assert_eq!(call(&client, "session.park_clean", wrong)["parked"], false);
    script(&client, BUILD);
    assert_eq!(call(&client, "session.info", json!({}))["dirty"], true);
    assert_eq!(
        call(&client, "session.park_clean", params.clone())["parked"],
        false
    );
    assert_eq!(client.ping().unwrap()["pid"], info["pid"]);
    assert_eq!(
        script(&client, "return D.objects['ParkedCube'].location.x"),
        1.25
    );
    call(
        &client,
        "session.save",
        json!({"path":root.0.join("upgrade.blend")}),
    );
    assert_eq!(call(&client, "session.park_clean", params)["parked"], true);
    ba_supervisor::parking::after_park(&mgr.runtime_root, name).unwrap();
    let resumed = open(mgr, name);
    assert_ne!(resumed.ping().unwrap()["pid"], info["pid"]);
    assert_eq!(
        script(&resumed, "return D.objects['ParkedCube'].location.x"),
        1.25
    );
}

fn make_snow_quad_frame(frame: u32, x_min: f32, x_max: f32, z: f32) -> ba_snow_gpu::SnowFrame {
    ba_snow_gpu::SnowFrame {
        frame,
        mesh: ba_snow_gpu::SnowMesh {
            positions: vec![
                [x_min, -4.0, z],
                [x_max, -4.0, z],
                [x_max, 4.0, z],
                [x_min, 4.0, z],
            ],
            normals: vec![[0.0, 0.0, 1.0]; 4],
            indices: vec![0, 1, 2, 0, 2, 3],
            surface: vec![[0.2, 0.0, 0.05, 1.0]; 4],
            velocities: vec![[0.0, 0.0, 0.0]; 4],
            stain: vec![[0.0, 0.0, 0.0, 0.0]; 4],
            glaze: vec![0.0; 4],
        },
        air: Vec::new(),
        ..Default::default()
    }
}

fn mean_luma(path: &Path) -> f64 {
    let img = image::open(path)
        .unwrap_or_else(|e| panic!("open {}: {e}", path.display()))
        .to_rgba8();
    let sum: f64 = img
        .pixels()
        .map(|p| 0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2]))
        .sum();
    sum / f64::from(img.width() * img.height())
}

#[test]
fn idle_park_and_resume_preserves_bsnow_for_render() {
    use ba_core::dom::{Kind, NativeEngine, ResetSpec};
    use ba_ffi::sim_persist::{
        PersistedSimSources, PersistedSnowSource, write_persisted_sim_sources,
    };

    let tmp = Tmp::new("bsnow-park");
    let root = tmp.0.canonicalize().unwrap();
    let cache_dir = root.join("snow_cache");
    std::fs::create_dir_all(&cache_dir).unwrap();

    // Frame 0 covers the whole camera view; frame 1 covers only the left half.
    ba_snow_gpu::cache::write_frame(&cache_dir, &make_snow_quad_frame(0, -4.0, 4.0, 0.0)).unwrap();
    ba_snow_gpu::cache::write_frame(&cache_dir, &make_snow_quad_frame(1, -4.0, -0.2, 0.0)).unwrap();
    let f0_raw = std::fs::read(cache_dir.join(ba_snow_gpu::cache::frame_name(0))).unwrap();
    assert_eq!(&f0_raw[..8], &ba_snow_gpu::cache::MAGIC_V2);

    let bytes = ResetSpec {
        width: 64,
        height: 64,
        samples: 4,
        fps: 24,
        factory: true,
    }
    .encode()
    .unwrap();
    let mut eng = NativeEngine::from_bytes(&bytes).unwrap();
    eng.rna_set_str("scene.render.engine", "CYCLES").unwrap();
    if let Ok(cube) = eng.find(Kind::Object, "Cube") {
        eng.remove(cube).unwrap();
    }
    let cam = eng.find(Kind::Object, "Camera").unwrap();
    eng.set_vec(cam, "location", &[0.0, 0.0, 5.0]).unwrap();
    eng.set_vec(cam, "rotation_euler", &[0.0, 0.0, 0.0]).unwrap();
    let light = eng.find(Kind::Object, "Light").unwrap();
    eng.set_vec(light, "location", &[0.0, 0.0, 4.0]).unwrap();
    if let Ok(Some(light_data)) = eng.ptr(light, "data") {
        eng.set_json(light_data, "energy", json!(3000.0)).unwrap();
    }
    let snow_mat = eng.create(Kind::Material, "Snow.Look").unwrap();
    let _ = eng.set_bool(snow_mat, "use_fake_user", true);
    eng.flush_deferred().unwrap();

    let bare_blend = root.join("bare.blend");
    eng.file_save_exact(&bare_blend).unwrap();

    write_persisted_sim_sources(
        &mut eng,
        &PersistedSimSources {
            snow: vec![PersistedSnowSource {
                index: 0,
                cache_dir: cache_dir.to_string_lossy().into_owned(),
                fps: 24.0,
                last_frame: 1,
                show_powder_mesh: false,
                mist_density: 0.0,
                mist_cell: 0.1,
                snow_material: "Snow.Look".into(),
                flake_material: String::new(),
                powder_material: String::new(),
                contact_targets: Vec::new(),
            }],
            liquids: vec![],
        },
    )
    .unwrap();
    assert!(eng.find(Kind::Object, "Snow.0.Surface").is_err());
    let snow_blend = root.join("snow.blend");
    eng.file_save_exact(&snow_blend).unwrap();
    drop(eng);

    let manager = manager_with(&root, false, 1, IDLE, 4 * GIB);
    let _cleanup = Cleanup(manager.clone());
    let name = NAMES[0];

    let client = open(&manager, name);
    let pid_before = client.ping().unwrap()["pid"].as_u64().unwrap();
    call(&client, "session.open", json!({"path": snow_blend}));
    // Save via session.save before parking to verify BASIMSRC survives both
    // session.save and the subsequent idle-park checkpoint.
    let saved_blend = root.join("snow_saved.blend");
    call(&client, "session.save", json!({"path": saved_blend}));

    wait_until_parked(&manager, name);

    let resumed = open(&manager, name);
    let pid_after = resumed.ping().unwrap()["pid"].as_u64().unwrap();
    assert_ne!(pid_after, pid_before, "session must resume in a fresh daemon");

    let f0_png = root.join("f0.png");
    let f1_png = root.join("f1.png");
    let bare_png = root.join("bare.png");
    for (frame, out) in [(0, &f0_png), (1, &f1_png)] {
        call(
            &resumed,
            "render.frame",
            json!({
                "frame": frame,
                "engine": "CYCLES",
                "samples": 4,
                "width": 64,
                "height": 64,
                "attach": "none",
                "path": out.display().to_string(),
            }),
        );
        assert!(out.is_file(), "missing rendered frame {}", out.display());
    }

    call(&resumed, "session.open", json!({"path": bare_blend}));
    call(
        &resumed,
        "render.frame",
        json!({
            "frame": 0,
            "engine": "CYCLES",
            "samples": 4,
            "width": 64,
            "height": 64,
            "attach": "none",
            "path": bare_png.display().to_string(),
        }),
    );

    let luma_bare = mean_luma(&bare_png);
    let luma_f0 = mean_luma(&f0_png);
    let luma_f1 = mean_luma(&f1_png);
    assert!(
        luma_f0 > luma_bare + 20.0,
        "resumed frame 0 rendered bare ground: f0={luma_f0:.2}, bare={luma_bare:.2}"
    );
    assert!(
        luma_f1 > luma_bare + 5.0 && luma_f0 > luma_f1 + 5.0,
        "resumed frame 1 must bind distinct half-covered snow: f0={luma_f0:.2}, f1={luma_f1:.2}, bare={luma_bare:.2}"
    );
}

/// A linked scene wakes as it was parked, and still refuses to render once its library was
/// edited in between: the wake must not take the edited file for the one the session read.
#[test]
fn idle_park_and_resume_keeps_linked_libraries() {
    use ba_core::dom::{Kind, NativeEngine, ResetSpec};

    let tmp = Tmp::new("linked-park");
    let root = tmp.0.canonicalize().unwrap();
    let bytes = ResetSpec {
        factory: true,
        ..Default::default()
    }
    .encode()
    .unwrap();
    let mut engine = NativeEngine::from_bytes(&bytes).unwrap();
    let (master, shot) = (root.join("master.blend"), root.join("shot.blend"));
    engine.file_save_exact(&shot).unwrap();
    // An action holds arrays of pointers, which the digest hashes as they are.
    let cube = engine.find(Kind::Object, "Cube").unwrap();
    engine
        .keyframe_insert(cube, "location", -1, Some(1.0))
        .unwrap();
    engine.file_save_exact(&master).unwrap();
    drop(engine);

    let manager = manager_with(&root, false, 1, IDLE, 4 * GIB);
    let _cleanup = Cleanup(manager.clone());
    let name = NAMES[0];
    let digest = |client: &SessionClient| {
        call(client, "session.info", json!({"digest": true}))["digest"].clone()
    };
    let render = |client: &SessionClient, file: &str| {
        client.call(
            "render.frame",
            json!({
                "preset": "workbench",
                "width": 64,
                "height": 64,
                "attach": "none",
                "path": root.join(file),
            }),
        )
    };

    let client = open(&manager, name);
    call(&client, "session.open", json!({"path": shot}));
    call(
        &client,
        "asset.load",
        json!({
            "path": master,
            "link": true,
            "override": true,
            "datablocks": {"objects": ["Cube"]},
        }),
    );
    let parked = digest(&client);
    render(&client, "live.png").expect("render before the park");
    wait_until_parked(&manager, name);

    let resumed = open(&manager, name);
    assert_eq!(digest(&resumed), parked);
    render(&resumed, "woken.png").expect("render after the wake");
    wait_until_parked(&manager, name);

    let mut edited = std::fs::read(&master).unwrap();
    edited.push(0);
    std::fs::write(&master, edited).unwrap();
    let resumed = open(&manager, name);
    assert_eq!(digest(&resumed), parked);
    let error = render(&resumed, "stale.png").unwrap_err().to_string();
    assert!(error.contains("linked library changed"), "{error}");
}