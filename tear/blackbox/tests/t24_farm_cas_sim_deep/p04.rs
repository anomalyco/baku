//! T24-deep P04: single-upload P2P fan-out, hierarchical multi-cluster fan-out,
//! shared-CAS reuse, incremental delta upload, concurrent identical blob
//! publication, cache budget policy/env precedence, and warm-worker zero
//! re-upload. Every test drives real ba / ba-daemon processes and asserts only
//! external CLI/status/PNG/shared-CAS outcomes.

use crate::farm_deep_common::*;
use ba_tear_bb::oracles::{ImageStats, image_diff, read_image, write_solid_png};
use ba_tear_bb::{
    CmdOut, FarmCluster, FarmNode, Sandbox, bb_property, require_blood, require_cycles,
    run_command, wait_until, wait_until_some,
};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::ffi::CString;
use std::fs;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;
use tear_pbt::prelude::*;

const KIB: u64 = 1024;
const MIB: u64 = 1024 * KIB;
const GIB: u64 = 1024 * MIB;
const RENDER_WAIT: Duration = Duration::from_secs(180);

const MASTER_TEX_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    s.frame_range(1i32, 12i32)?
    let mg = s.material("GreenMat", baku.pbr(0.6, 0.6, 0.6, 0.0, 0.5))?.albedo_map("green.png")?
    let mt = s.material("TintMat", baku.pbr(0.7, 0.7, 0.7, 0.0, 0.5))?.albedo_map("zzcol.png")?
    let _ = s.box("Hero", 1.2, 1.2, 1.2)?.at(-1.05, 0.0, 0.0)?.mat(mg)?
    let _ = s.box("Tint", 1.2, 1.2, 1.2)?.at(1.05, 0.0, 0.0)?.mat(mt)?
    s.save_blend_ex("master.blend", baku.SaveBlendOptions { relative_remap: true, autopack: false, compress: false, copy: false })?
}
"#;

const STAGE_SHOT_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    s.frame_range(1i32, 12i32)?
    s.sky(0.05, 0.05, 0.06)?
    let _ = s.light(baku.point(1200.0, 0.2).at(2.0, -2.5, 3.0))?
    s.shot(baku.Shot { frame: 1u32, name: "Main", camera: baku.camera(45.0).at(0.0, -5.6, 1.0).look_at(0.0, 0.0, 0.0) })?
    s.save_blend_ex("shot.blend", baku.SaveBlendOptions { relative_remap: true, autopack: false, compress: false, copy: false })?
}
"#;

struct LinkedFixture {
    shot_blend: PathBuf,
    zzcol: PathBuf,
    total_files: u64,
    green_bytes: u64,
}

struct RenderSpec<'a> {
    out: &'a Path,
    worker: Option<&'a str>,
    frames: &'a str,
    width: u32,
    height: u32,
    samples: u32,
}

fn frame_list(frames: &[i32]) -> String {
    frames
        .iter()
        .map(|f| f.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

fn run_script_in(sb: &Sandbox, session: &str, prop: &str, cwd: &Path, script: &Path) {
    let mut cmd = sb.ba_cmd();
    cmd.current_dir(cwd)
        .arg("run")
        .arg(script)
        .args(["--session", session, "--no-qa"]);
    let out = run_command(cmd, None, Duration::from_secs(120))
        .unwrap_or_else(|e| panic!("{prop}: spawn ba run: {e:#}"));
    out.assert_ok(prop);
}

fn load_linked_assets(
    sb: &Sandbox,
    session: &str,
    prop: &str,
    blend: &Path,
    master: &Path,
    objects: &[&str],
) {
    open_blend(sb, session, prop, blend);
    let load = json!({
        "path": path_str(master),
        "link": true,
        "override": true,
        "relative": true,
        "datablocks": { "objects": objects },
    })
    .to_string();
    let out = sb
        .ba_session(session, &["asset.load", "--json", load.as_str()])
        .unwrap_or_else(|e| panic!("{prop}: spawn asset.load: {e:#}"));
    out.assert_ok(prop);
    let save = json!({ "path": path_str(blend) }).to_string();
    let out = sb
        .ba_session(session, &["session.save", "--json", save.as_str()])
        .unwrap_or_else(|e| panic!("{prop}: spawn session.save: {e:#}"));
    out.assert_ok(prop);
}

fn write_linked_fixture(
    cluster: &mut FarmCluster,
    session: &str,
    prop: &str,
    dim: u32,
    seed: u64,
) -> LinkedFixture {
    let studio = cluster.home.sb.work_dir.clone();
    cluster
        .home
        .sb
        .extra_env
        .push(("BAKU_FARM_ASSET_ROOT".into(), path_str(&studio)));
    let assets = studio.join("assets");
    fs::create_dir_all(&assets).expect("create linked assets dir");
    let green_path = assets.join("green.png");
    let zzcol_path = assets.join("zzcol.png");
    write_noise_png(&green_path, dim, dim, seed, [0, 255, 0]).expect("write green noise png");
    write_solid_png(&zzcol_path, 32, 32, [240, 20, 20, 255]).expect("write tint png");
    let green_bytes = fs::metadata(&green_path).expect("stat green.png").len();
    let master = cluster
        .home
        .sb
        .write_file("p04_master.blood", MASTER_TEX_BLOOD)
        .expect("write master script");
    run_script_in(&cluster.home.sb, "p04_author", prop, &assets, &master);
    let master_blend = assets.join("master.blend");
    assert!(
        master_blend.is_file(),
        "{prop}: master.blend missing at {}",
        master_blend.display()
    );
    let stage = cluster
        .home
        .sb
        .write_file("p04_stage.blood", STAGE_SHOT_BLOOD)
        .expect("write stage script");
    run_script_in(&cluster.home.sb, "p04_stage", prop, &studio, &stage);
    let shot_blend = studio.join("shot.blend");
    assert!(
        shot_blend.is_file(),
        "{prop}: shot.blend missing at {}",
        shot_blend.display()
    );
    cluster
        .pair_all(session, BOOT_WAIT)
        .unwrap_or_else(|e| panic!("{prop}: pair setup session: {e:#}"));
    load_linked_assets(
        &cluster.home.sb,
        session,
        prop,
        &shot_blend,
        &master_blend,
        &["Hero", "Tint"],
    );
    // Blood's `.albedo_map` packs `green.png` and `zzcol.png` directly into
    // `master.blend` (so the farm bundle transfers `shot.blend` + `master.blend`
    // without re-uploading the standalone PNG files separately).
    let total_files = fs::metadata(&shot_blend)
        .expect("stat shot.blend")
        .len()
        .checked_add(
            fs::metadata(&master_blend)
                .expect("stat master.blend")
                .len(),
        )
        .expect("master size fits u64");
    LinkedFixture {
        shot_blend,
        zzcol: zzcol_path,
        total_files,
        green_bytes,
    }
}

fn render_cmd(sb: &Sandbox, session: &str, spec: &RenderSpec<'_>) -> Command {
    let width = spec.width.to_string();
    let height = spec.height.to_string();
    let samples = spec.samples.to_string();
    let mut cmd = sb.ba_cmd();
    cmd.arg("--session")
        .arg(session)
        .arg("render.sequence")
        .arg("--out_dir")
        .arg(spec.out)
        .arg("--frames")
        .arg(spec.frames)
        .args(["--engine", "CYCLES", "--device", "CPU"])
        .arg("--width")
        .arg(&width)
        .arg("--height")
        .arg(&height)
        .arg("--samples")
        .arg(&samples)
        .args(["--farm-calibration", "off"]);
    if let Some(worker) = spec.worker {
        cmd.args(["--worker", worker]);
    }
    cmd
}

fn render_seq_ok(sb: &Sandbox, session: &str, spec: &RenderSpec<'_>, prop: &str) -> CmdOut {
    let cmd = render_cmd(sb, session, spec);
    let out = run_command(cmd, None, RENDER_WAIT)
        .unwrap_or_else(|e| panic!("{prop}: spawn render.sequence: {e:#}"));
    out.assert_ok(prop);
    out
}

fn spawn_render(
    sb: &Sandbox,
    session: &str,
    spec: &RenderSpec<'_>,
    tag: &str,
    prop: &str,
) -> ChildGuard {
    let cmd = render_cmd(sb, session, spec);
    ChildGuard::spawn(cmd, &sb.logs_dir, tag)
        .unwrap_or_else(|e| panic!("{prop}: spawn {tag}: {e:#}"))
}

fn wait_complete_job(home: &FarmNode, session: &str, total: u64, prop: &str) -> Value {
    wait_farm_job(
        home,
        RENDER_WAIT,
        &format!("complete farm job for session {session} with {total} frames"),
        prop,
        |job| {
            job.get("session").and_then(Value::as_str) == Some(session)
                && job.get("stage").and_then(Value::as_str) == Some("complete")
                && job.get("total").and_then(Value::as_u64) == Some(total)
                && job.get("verified").and_then(Value::as_u64) == Some(total)
        },
    )
}

fn job_u64(job: &Value, field: &str, prop: &str) -> u64 {
    job.get(field)
        .and_then(Value::as_u64)
        .unwrap_or_else(|| panic!("{prop}: job missing numeric field {field}: {job}"))
}

fn job_payload(job: &Value, prop: &str) -> u64 {
    job_u64(job, "home_scene_bytes_sent", prop)
        + job_u64(job, "cache_hit_bytes", prop)
        + job_u64(job, "peer_bytes_transferred", prop)
}

fn worker_metric(status: &Value, id: &str, key: &str, prop: &str) -> u64 {
    farm_worker(status, id)
        .unwrap_or_else(|| panic!("{prop}: missing worker row {id}: {status}"))
        .get(key)
        .and_then(Value::as_u64)
        .unwrap_or_else(|| panic!("{prop}: worker {id} missing numeric {key}: {status}"))
}

fn job_lane_verified(job: &Value, worker_id: &str) -> Option<u64> {
    job.get("lanes")
        .and_then(Value::as_array)?
        .iter()
        .find_map(|lane| {
            (lane.get("id").and_then(Value::as_str) == Some(worker_id))
                .then(|| lane.get("verified").and_then(Value::as_u64).unwrap_or(0))
        })
}

fn assert_scene_1x(label: &str, bytes: u64, total_files: u64, prop: &str) {
    let floor = total_files.saturating_sub(64 * KIB);
    let ceil = total_files + 64 * KIB;
    assert!(
        (floor..=ceil).contains(&bytes),
        "{prop}: {label} expected about one scene copy ({total_files} bytes), got {bytes}"
    );
}

fn verify_frame(out: &Path, frame: i32, width: u32, height: u32, prop: &str) -> ImageStats {
    let path = out.join(format!("frame_{frame:04}.png"));
    assert!(
        path.is_file(),
        "{prop}: missing rendered frame {frame} at {}",
        path.display()
    );
    let img =
        read_image(&path).unwrap_or_else(|e| panic!("{prop}: decode {}: {e:#}", path.display()));
    assert_eq!(
        (img.width, img.height),
        (width, height),
        "{prop}: frame {frame} wrong dimensions {}x{}",
        img.width,
        img.height
    );
    assert!(
        img.non_black_frac > 0.05,
        "{prop}: frame {frame} nearly blank (non_black_frac={})",
        img.non_black_frac
    );
    img
}

fn assert_parity_images(a: &ImageStats, b: &ImageStats, prop: &str) {
    let diff = image_diff(a, b).unwrap_or_else(|e| panic!("{prop}: image_diff: {e:#}"));
    assert!(
        diff.mae <= 2.0 && diff.max_err <= 32,
        "{prop}: pixel parity diverged: mae={} max_err={}",
        diff.mae,
        diff.max_err
    );
}

fn assert_green_tinted(out: &Path, frames: &[i32], width: u32, height: u32, prop: &str) {
    for &frame in frames {
        let img = verify_frame(out, frame, width, height, prop);
        // `Hero` (green noise texture) sits on the left half of the frame while
        // `Tint` (red box) sits on the right half; inspect the left ROI and
        // confirm green exceeds both red and blue (and not missing-texture magenta).
        let left = img.roi_mean(0, height / 4, width / 2, (height * 3) / 4);
        assert!(
            left[1] > left[0] + 3.0 && left[1] > left[2] + 5.0,
            "{prop}: frame {frame} left Hero ROI is not green-tinted (rgb {:.1},{:.1},{:.1})",
            left[0],
            left[1],
            left[2]
        );
    }
}

fn wait_all_workers_cached(home: &FarmNode, ids: &[String], min_used: u64, prop: &str) -> Value {
    home.wait_status(
        BOOT_WAIT,
        "all workers report staged cache telemetry",
        |st| {
            ids.iter().all(|id| {
                farm_worker(st, id).is_some_and(|row| {
                    let used = row
                        .get("cache_used_bytes")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    let budget = row
                        .get("cache_budget_bytes")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    used >= min_used && budget >= used && budget > 0
                })
            })
        },
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}\n{}", home.dump_logs()))
}

fn wait_children_exit(c1: &mut ChildGuard, c2: &mut ChildGuard, what: &str, prop: &str) {
    let desc = format!("{prop}: {what}");
    let waited = wait_until(
        Duration::from_secs(120),
        Duration::from_millis(20),
        &desc,
        || c1.try_wait().is_some() && c2.try_wait().is_some(),
    );
    if let Err(e) = waited {
        c1.kill_group();
        c2.kill_group();
        panic!(
            "{prop}: {what}: {e:#}\nout1={}\nerr1={}\nout2={}\nerr2={}",
            c1.stdout_text(),
            c1.stderr_text(),
            c2.stdout_text(),
            c2.stderr_text()
        );
    }
    let ok1 = c1.try_wait().map(|s| s.success()).unwrap_or(false);
    let ok2 = c2.try_wait().map(|s| s.success()).unwrap_or(false);
    assert!(
        ok1 && ok2,
        "{prop}: {what}: render failed: ok1={ok1} ok2={ok2}\nout1={}\nerr1={}\nout2={}\nerr2={}",
        c1.stdout_text(),
        c1.stderr_text(),
        c2.stdout_text(),
        c2.stderr_text()
    );
}

fn scan_shared_cas_strict(root: &Path) -> Result<BTreeMap<String, Vec<u8>>, String> {
    for path in walk_regular_files(root) {
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        let Some(stem) = name.strip_suffix(".chunk") else {
            return Err(format!("unexpected shared CAS file {}", path.display()));
        };
        if !is_lower_hex(stem, 64) {
            return Err(format!("invalid shared CAS chunk name {}", path.display()));
        }
    }
    check_shared_cas(root)
}

fn scan_shared_cas_active(root: &Path) -> Result<BTreeMap<String, Vec<u8>>, String> {
    let mut map = BTreeMap::new();
    for path in walk_regular_files(root) {
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_owned();
        if name.starts_with(".tmp.") {
            continue;
        }
        let Some(stem) = name.strip_suffix(".chunk") else {
            return Err(format!("unexpected shared CAS file {}", path.display()));
        };
        if !is_lower_hex(stem, 64) {
            return Err(format!("invalid shared CAS chunk name {}", path.display()));
        }
        let bytes = fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let actual = blake3::hash(&bytes).to_hex().to_string();
        if actual != stem {
            return Err(format!(
                "shared CAS chunk {} changed mid-write: name {stem}, actual {actual}",
                path.display()
            ));
        }
        let bucket = path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        if bucket != &actual[..2] {
            return Err(format!(
                "shared CAS chunk {} in bucket {bucket}, expected {}",
                path.display(),
                &actual[..2]
            ));
        }
        map.insert(actual, bytes);
    }
    Ok(map)
}

fn available_bytes(path: &Path) -> u64 {
    let c = CString::new(path.as_os_str().as_bytes())
        .unwrap_or_else(|e| panic!("statvfs path contains NUL: {e}"));
    let mut st = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    // SAFETY: c is a live NUL-terminated path and st points to writable storage for one statvfs struct.
    let rc = unsafe { libc::statvfs(c.as_ptr(), st.as_mut_ptr()) };
    assert_eq!(rc, 0, "statvfs failed for {}", path.display());
    // SAFETY: statvfs returned 0 and initialized the entire statvfs struct.
    let st = unsafe { st.assume_init() };
    #[cfg(target_os = "macos")]
    let blocks = u64::from(st.f_bavail);
    #[cfg(not(target_os = "macos"))]
    let blocks = st.f_bavail;
    blocks.saturating_mul(st.f_frsize)
}

fn wait_worker_local(
    worker: &FarmNode,
    wid: &str,
    prop: &str,
    max_age_ms: u64,
    mut budget_ok: impl FnMut(u64) -> bool,
) -> (Value, u64) {
    let status = worker
        .wait_status(
            Duration::from_secs(30),
            "worker-local farm snapshot",
            |st| {
                st.pointer("/farm/role").and_then(Value::as_str) == Some("worker")
                    && st.pointer("/farm/stale").and_then(Value::as_bool) == Some(false)
                    && st
                        .pointer("/farm/age_ms")
                        .and_then(Value::as_u64)
                        .is_some_and(|age| age <= max_age_ms)
                    && st.pointer("/farm/workers/0/id").and_then(Value::as_str) == Some(wid)
                    && st
                        .pointer("/farm/workers/0/cache_budget_bytes")
                        .and_then(Value::as_u64)
                        .is_some_and(|budget| budget > 0 && budget_ok(budget))
            },
        )
        .unwrap_or_else(|e| panic!("{prop}: {e:#}\n{}", worker.dump_logs()));
    let budget = worker_metric(&status, wid, "cache_budget_bytes", prop);
    (status, budget)
}

fn run_worker_resume_with_env(worker: &FarmNode, env: Option<(&str, &str)>, prop: &str) -> CmdOut {
    let mut cmd = worker.sb.daemon_cmd();
    cmd.args(["--farm-worker", "--resume", "--cpu"]);
    if let Some((key, value)) = env {
        cmd.env(key, value);
    }
    run_command(cmd, None, Duration::from_secs(20))
        .unwrap_or_else(|e| panic!("{prop}: spawn worker resume: {e:#}"))
}

// ---------------------------------------------------------------------------
// P-BB-24D-04: single Upload + P2P fan-out across four workers.
// ---------------------------------------------------------------------------

#[test]
fn p_bb_24d_04_single_upload_p2p_fanout_four_workers() {
    let prop = "P-BB-24-4";
    let Some(real) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let _slow = SlowCyclesRuntime::new(real.as_path(), 0.0, "p04fan").expect("slow cycles runtime");
    let mut cluster = FarmCluster::with_config(
        "t24-p04-fan",
        4,
        json!({ "loopback": true, "device": "CPU" }),
        Some(_slow.bins.clone()),
    )
    .expect("fan cluster");
    let fx = write_linked_fixture(&mut cluster, "setup", prop, 1536, 0x24D0_0401);
    assert!(
        fx.green_bytes > 4 * MIB,
        "{prop}: noise texture too small ({} bytes)",
        fx.green_bytes
    );
    cluster
        .pair_all("fan", BOOT_WAIT)
        .expect("pair fan session");
    open_blend(&cluster.home.sb, "fan", prop, &fx.shot_blend);
    for node in std::iter::once(&cluster.home).chain(cluster.workers.iter()) {
        set_node_cycles_delay(&node.sb, 0.3);
    }
    let frames: Vec<i32> = (1..=12).collect();
    let frames_str = frame_list(&frames);
    let out_dir = cluster.home.sb.path("fan_out");
    let spec = RenderSpec {
        out: &out_dir,
        worker: None,
        frames: &frames_str,
        width: 128,
        height: 128,
        samples: 1,
    };
    render_seq_ok(&cluster.home.sb, "fan", &spec, prop);
    let job = wait_complete_job(&cluster.home, "fan", 12, prop);
    let home_scene = job_u64(&job, "home_scene_bytes_sent", prop);
    let home_total = job_u64(&job, "home_bytes_sent", prop);
    let peer = job_u64(&job, "peer_bytes_transferred", prop);
    let hits = job_u64(&job, "cache_hit_bytes", prop);
    assert_scene_1x(
        "single-upload home_scene_bytes_sent",
        home_scene,
        fx.total_files,
        prop,
    );
    assert!(
        home_scene < fx.total_files * 2,
        "{prop}: Home uploaded scene more than twice (home_scene={home_scene}, scene={}): {job}",
        fx.total_files
    );
    assert!(
        home_scene >= fx.green_bytes,
        "{prop}: Home scene bytes below texture size: {job}"
    );
    assert!(
        home_total >= home_scene && home_total <= fx.total_files + 256 * KIB,
        "{prop}: Home total sent bytes out of bounds (total={home_total}, scene={}): {job}",
        fx.total_files
    );
    assert!(
        peer >= 2 * fx.green_bytes,
        "{prop}: P2P fan-out transferred too few peer bytes (peer={peer}, texture={}): {job}",
        fx.green_bytes
    );
    assert!(
        job_u64(&job, "p2p_succeeded", prop) > 0,
        "{prop}: no P2P seed receipts recorded: {job}"
    );
    assert_eq!(
        job.get("p2p_fallback_reasons")
            .cloned()
            .unwrap_or(Value::Null),
        json!({}),
        "{prop}: unexpected P2P fallbacks: {job}"
    );
    assert!(
        hits <= 64 * KIB,
        "{prop}: cold workers reported large cache hits: {job}"
    );
    let mut lane_sum = 0u64;
    for wid in &cluster.worker_ids {
        let verified = job_lane_verified(&job, wid)
            .unwrap_or_else(|| panic!("{prop}: worker {wid} missing from lanes: {job}"));
        assert!(
            verified >= 1,
            "{prop}: worker {wid} rendered no frames (lanes={}): {job}",
            job.get("lanes").cloned().unwrap_or(Value::Null)
        );
        lane_sum += verified;
    }
    let home_frames = job_u64(&job, "home_frames", prop);
    assert_eq!(
        home_frames + lane_sum,
        12,
        "{prop}: home_frames + remote lanes must partition 12 frames: {job}"
    );
    assert_green_tinted(&out_dir, &frames, 128, 128, prop);

    let status = wait_all_workers_cached(&cluster.home, &cluster.worker_ids, fx.green_bytes, prop);
    let mut sum_home = 0u64;
    let mut peer_workers = 0usize;
    let mut small_home = 0usize;
    for wid in &cluster.worker_ids {
        let wh = worker_metric(&status, wid, "home_bytes_sent", prop);
        let wp = worker_metric(&status, wid, "peer_bytes_transferred", prop);
        sum_home += wh;
        if wp >= fx.green_bytes / 2 {
            peer_workers += 1;
        }
        if wh <= fx.total_files / 2 + 64 * KIB {
            small_home += 1;
        }
        assert!(
            wh <= fx.total_files + 64 * KIB,
            "{prop}: worker {wid} received more than one scene copy from Home ({wh} > {}): {status}",
            fx.total_files
        );
    }
    assert!(
        (fx.total_files.saturating_sub(64 * KIB)..=fx.total_files + 256 * KIB).contains(&sum_home),
        "{prop}: aggregate per-worker Home bytes {sum_home} not about one scene copy ({}): {status}",
        fx.total_files
    );
    assert!(
        peer_workers >= 2,
        "{prop}: fewer than two workers pulled chunks peer-to-peer: {status}"
    );
    assert!(
        small_home >= 2,
        "{prop}: fewer than two workers avoided a full Home upload: {status}"
    );
}

// ---------------------------------------------------------------------------
// P-BB-24D-04: hierarchical 2x2 multi-cluster fan-out.
// ---------------------------------------------------------------------------

#[test]
fn p_bb_24d_04_multi_cluster_hierarchical_fanout_2x2() {
    let prop = "P-BB-24-4";
    let Some(real) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let _slow = SlowCyclesRuntime::new(real.as_path(), 0.0, "p04mc").expect("slow cycles runtime");
    let mut cluster = FarmCluster::with_config(
        "t24-p04-cluster",
        4,
        json!({ "loopback": true, "device": "CPU" }),
        Some(_slow.bins.clone()),
    )
    .expect("cluster");
    let eu_policy = json!({
        "loopback": true,
        "device": "CPU",
        "cluster_id": "cloud:lab:eu-west",
    });
    cluster.workers[0]
        .sb
        .write_farm_policy(&eu_policy)
        .expect("write w0 policy");
    cluster.workers[1]
        .sb
        .write_farm_policy(&eu_policy)
        .expect("write w1 policy");
    for idx in [2usize, 3usize] {
        cluster.workers[idx]
            .sb
            .extra_env
            .retain(|(key, _)| key != "BAKU_CLUSTER_ID");
        cluster.workers[idx]
            .sb
            .extra_env
            .push(("BAKU_CLUSTER_ID".into(), "cloud:lab:us-east".into()));
    }
    let fx = write_linked_fixture(&mut cluster, "setup", prop, 1536, 0x24D0_0402);
    assert!(
        fx.green_bytes > 4 * MIB,
        "{prop}: noise texture too small ({} bytes)",
        fx.green_bytes
    );
    cluster
        .pair_all("mc", BOOT_WAIT)
        .expect("pair multi-cluster session");
    open_blend(&cluster.home.sb, "mc", prop, &fx.shot_blend);
    for node in std::iter::once(&cluster.home).chain(cluster.workers.iter()) {
        set_node_cycles_delay(&node.sb, 0.3);
    }
    let frames: Vec<i32> = (1..=12).collect();
    let frames_str = frame_list(&frames);
    let out_dir = cluster.home.sb.path("mc_out");
    let spec = RenderSpec {
        out: &out_dir,
        worker: None,
        frames: &frames_str,
        width: 128,
        height: 128,
        samples: 1,
    };
    render_seq_ok(&cluster.home.sb, "mc", &spec, prop);
    let job = wait_complete_job(&cluster.home, "mc", 12, prop);
    let home_scene = job_u64(&job, "home_scene_bytes_sent", prop);
    let peer = job_u64(&job, "peer_bytes_transferred", prop);
    let hits = job_u64(&job, "cache_hit_bytes", prop);
    assert_scene_1x(
        "multi-cluster home_scene_bytes_sent",
        home_scene,
        fx.total_files,
        prop,
    );
    assert!(
        home_scene < fx.total_files * 3 / 2,
        "{prop}: Home uploaded more than 1.5x scene across two clusters ({home_scene} vs {}): {job}",
        fx.total_files
    );
    assert!(
        peer >= 2 * fx.green_bytes,
        "{prop}: hierarchical fan-out peer bytes too small (peer={peer}, texture={}): {job}",
        fx.green_bytes
    );
    assert!(
        job_u64(&job, "p2p_succeeded", prop) > 0,
        "{prop}: no P2P seed receipts recorded: {job}"
    );
    assert_eq!(
        job.get("p2p_fallback_reasons")
            .cloned()
            .unwrap_or(Value::Null),
        json!({}),
        "{prop}: unexpected P2P fallbacks: {job}"
    );
    assert!(
        hits <= 64 * KIB,
        "{prop}: cold multi-cluster workers reported large cache hits: {job}"
    );
    let mut lane_sum = 0u64;
    for wid in &cluster.worker_ids {
        let verified = job_lane_verified(&job, wid)
            .unwrap_or_else(|| panic!("{prop}: worker {wid} missing from lanes: {job}"));
        assert!(
            verified >= 1,
            "{prop}: worker {wid} rendered no frames in hierarchical run: {job}"
        );
        lane_sum += verified;
    }
    let home_frames = job_u64(&job, "home_frames", prop);
    assert_eq!(
        home_frames + lane_sum,
        12,
        "{prop}: home_frames + remote lanes must partition 12 frames: {job}"
    );
    assert_green_tinted(&out_dir, &frames, 128, 128, prop);

    let status = wait_all_workers_cached(&cluster.home, &cluster.worker_ids, fx.green_bytes, prop);
    let alpha_gateway = if cluster.worker_ids[0] < cluster.worker_ids[1] {
        cluster.worker_ids[0].clone()
    } else {
        cluster.worker_ids[1].clone()
    };
    let mut heavy = Vec::new();
    for wid in &cluster.worker_ids {
        if worker_metric(&status, wid, "home_bytes_sent", prop) > fx.total_files / 4 {
            heavy.push(wid.clone());
        }
    }
    assert_eq!(
        heavy.len(),
        1,
        "{prop}: expected exactly one origin cluster gateway to pull the scene from Home, got {heavy:?}: {status}"
    );
    assert_eq!(
        heavy[0], alpha_gateway,
        "{prop}: origin gateway must be the lexicographically smaller eu-west worker, got {} expected {alpha_gateway}: {status}",
        heavy[0]
    );
    let gateway_home = worker_metric(&status, &alpha_gateway, "home_bytes_sent", prop);
    assert_scene_1x(
        "gateway home_bytes_sent",
        gateway_home,
        fx.total_files,
        prop,
    );
    assert_eq!(
        worker_metric(&status, &alpha_gateway, "peer_bytes_transferred", prop),
        0,
        "{prop}: origin gateway must not pull scene chunks from peers: {status}"
    );
    let mut sum_home = 0u64;
    for wid in &cluster.worker_ids {
        let wh = worker_metric(&status, wid, "home_bytes_sent", prop);
        sum_home += wh;
        if wid == &alpha_gateway {
            continue;
        }
        assert!(
            wh <= 64 * KIB,
            "{prop}: non-gateway worker {wid} pulled more than descriptor bytes from Home ({wh}): {status}"
        );
        let wp = worker_metric(&status, wid, "peer_bytes_transferred", prop);
        assert!(
            wp >= fx.total_files - 64 * KIB,
            "{prop}: worker {wid} did not pull its full bundle from peers ({wp} vs {}): {status}",
            fx.total_files
        );
    }
    assert!(
        (fx.total_files.saturating_sub(64 * KIB)..=fx.total_files + 256 * KIB).contains(&sum_home),
        "{prop}: aggregate Home bytes across clusters {sum_home} not about one scene copy ({}): {status}",
        fx.total_files
    );
}

// ---------------------------------------------------------------------------
// P-BB-24D-04: shared CAS reuse and incremental texture delta upload.
// ---------------------------------------------------------------------------

#[test]
fn p_bb_24d_04_shared_cas_reuse_and_incremental_delta() {
    let prop = "P-BB-24-4";
    if require_cycles(prop).is_none() {
        return;
    }
    require_blood(prop);
    let mut cluster = FarmCluster::new("t24-p04-reuse", 2).expect("reuse cluster");
    let shared =
        make_shared_cas_dir(&cluster.home.sb.root, "shared-cas").expect("create shared cas dir");
    let shared_s = path_str(&shared);
    for worker in &mut cluster.workers {
        worker
            .sb
            .extra_env
            .push(("BAKU_SHARED_CACHE_DIR".into(), shared_s.clone()));
    }
    let fx = write_linked_fixture(&mut cluster, "setup", prop, 1536, 0x24D0_0403);
    assert!(
        fx.green_bytes > 4 * MIB,
        "{prop}: noise texture too small ({} bytes)",
        fx.green_bytes
    );
    let w0 = cluster.worker_ids[0].clone();
    let w1 = cluster.worker_ids[1].clone();

    // Phase A: cold worker populates the shared CAS with the full bundle.
    cluster.pair_worker("reuse_a", 0).expect("pair reuse_a");
    cluster
        .wait_remote_workers_idle(BOOT_WAIT)
        .expect("idle reuse_a");
    open_blend(&cluster.home.sb, "reuse_a", prop, &fx.shot_blend);
    let out_a = cluster.home.sb.path("reuse_a_out");
    let spec_a = RenderSpec {
        out: &out_a,
        worker: Some(w0.as_str()),
        frames: "1",
        width: 64,
        height: 64,
        samples: 1,
    };
    render_seq_ok(&cluster.home.sb, "reuse_a", &spec_a, prop);
    let cold = wait_complete_job(&cluster.home, "reuse_a", 1, prop);
    let cold_scene = job_u64(&cold, "home_scene_bytes_sent", prop);
    let cold_hits = job_u64(&cold, "cache_hit_bytes", prop);
    let cold_peer = job_u64(&cold, "peer_bytes_transferred", prop);
    assert_scene_1x(
        "cold pinned home_scene_bytes_sent",
        cold_scene,
        fx.total_files,
        prop,
    );
    assert!(
        cold_scene >= fx.green_bytes,
        "{prop}: cold pinned render sent less than the texture ({cold_scene} vs {}): {cold}",
        fx.green_bytes
    );
    assert!(
        cold_hits <= 64 * KIB,
        "{prop}: cold pinned render reported hits: {cold}"
    );
    assert_eq!(
        cold_peer, 0,
        "{prop}: pinned cold render used peers: {cold}"
    );
    let payload = cold_hits + cold_scene + cold_peer;
    assert_scene_1x("cold bundle payload", payload, fx.total_files, prop);
    let img_a = verify_frame(&out_a, 1, 64, 64, prop);

    let initial_map = wait_shared_settled(&shared, prop);
    let initial_clean = scan_shared_cas_strict(&shared)
        .unwrap_or_else(|e| panic!("{prop}: shared CAS not clean after phase A: {e}"));
    assert_eq!(
        initial_clean, initial_map,
        "{prop}: shared CAS changed after settling"
    );
    assert!(
        initial_map.len() >= 4,
        "{prop}: shared CAS holds too few chunk files: {}",
        initial_map.len()
    );
    let initial_total: u64 = initial_map.values().map(|v| v.len() as u64).sum();
    assert!(
        initial_total >= fx.green_bytes,
        "{prop}: shared CAS payload {initial_total} below texture bytes {}",
        fx.green_bytes
    );

    // Phase B: cold-local second worker reuses the shared CAS without uploading.
    cluster.pair_worker("reuse_b", 1).expect("pair reuse_b");
    cluster
        .wait_remote_workers_idle(BOOT_WAIT)
        .expect("idle reuse_b");
    open_blend(&cluster.home.sb, "reuse_b", prop, &fx.shot_blend);
    let out_b = cluster.home.sb.path("reuse_b_out");
    let spec_b = RenderSpec {
        out: &out_b,
        worker: Some(w1.as_str()),
        frames: "1",
        width: 64,
        height: 64,
        samples: 1,
    };
    render_seq_ok(&cluster.home.sb, "reuse_b", &spec_b, prop);
    let shared_job = wait_complete_job(&cluster.home, "reuse_b", 1, prop);
    let shared_scene = job_u64(&shared_job, "home_scene_bytes_sent", prop);
    let shared_home = job_u64(&shared_job, "home_bytes_sent", prop);
    let shared_hits = job_u64(&shared_job, "cache_hit_bytes", prop);
    let shared_peer = job_u64(&shared_job, "peer_bytes_transferred", prop);
    assert!(
        shared_scene <= 128 * KIB,
        "{prop}: shared CAS reuse still uploaded scene bytes from Home ({shared_scene}): {shared_job}"
    );
    assert!(
        shared_home <= 128 * KIB,
        "{prop}: shared CAS reuse sent non-descriptor bytes from Home ({shared_home}): {shared_job}"
    );
    assert_eq!(
        shared_peer, 0,
        "{prop}: shared CAS reuse used peers: {shared_job}"
    );
    assert!(
        shared_hits >= fx.green_bytes,
        "{prop}: shared CAS reuse reported too few cache hits ({shared_hits}): {shared_job}"
    );
    let shared_sum = shared_hits + shared_scene + shared_peer;
    assert!(
        shared_sum.abs_diff(payload) <= 64 * KIB,
        "{prop}: shared CAS reuse payload {shared_sum} diverged from cold payload {payload}: {shared_job}"
    );
    let img_b = verify_frame(&out_b, 1, 64, 64, prop);
    assert_parity_images(&img_a, &img_b, prop);
    wait_worker_state(
        &cluster.home,
        &w1,
        BOOT_WAIT,
        "shared CAS worker cache telemetry",
        prop,
        |row| {
            row.is_some_and(|r| {
                let used = r
                    .get("cache_used_bytes")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                let budget = r
                    .get("cache_budget_bytes")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                let peer = r
                    .get("peer_bytes_transferred")
                    .and_then(Value::as_u64)
                    .unwrap_or(u64::MAX);
                budget > 0 && used >= fx.green_bytes && used <= budget && peer == 0
            })
        },
    );

    // Phase C: tiny shot-level edit (add a bright blue box in front of the
    // camera, keeping the multi-MiB linked `master.blend` completely unchanged)
    // reuses all unchanged large chunks of `master.blend`.
    let _ = &fx.zzcol;
    cluster.pair_worker("reuse_c", 0).expect("pair reuse_c");
    cluster
        .wait_remote_workers_idle(BOOT_WAIT)
        .expect("idle reuse_c");
    open_blend(&cluster.home.sb, "reuse_c", prop, &fx.shot_blend);
    let delta_blood = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.02, 0.06, 0.90)?
}
"#;
    install_scene(&cluster.home.sb, "reuse_c", prop, delta_blood);
    let out_c = cluster.home.sb.path("reuse_c_out");
    let spec_c = RenderSpec {
        out: &out_c,
        worker: Some(w0.as_str()),
        frames: "1",
        width: 64,
        height: 64,
        samples: 1,
    };
    render_seq_ok(&cluster.home.sb, "reuse_c", &spec_c, prop);
    let delta_job = wait_complete_job(&cluster.home, "reuse_c", 1, prop);
    let delta_scene = job_u64(&delta_job, "home_scene_bytes_sent", prop);
    let delta_home = job_u64(&delta_job, "home_bytes_sent", prop);
    let delta_hits = job_u64(&delta_job, "cache_hit_bytes", prop);
    let delta_peer = job_u64(&delta_job, "peer_bytes_transferred", prop);
    assert!(
        delta_scene > 0 && delta_scene + fx.green_bytes <= payload + 256 * KIB,
        "{prop}: shot delta must upload far less than full scene ({delta_scene} vs {payload}): {delta_job}"
    );
    assert!(
        delta_home >= delta_scene && delta_home <= delta_scene + 128 * KIB,
        "{prop}: delta render sent excessive non-scene bytes ({delta_home} vs {delta_scene}): {delta_job}"
    );
    assert!(
        delta_hits >= fx.green_bytes,
        "{prop}: delta render failed to reuse the large texture cache ({delta_hits}): {delta_job}"
    );
    assert_eq!(
        delta_peer, 0,
        "{prop}: pinned delta render used peers: {delta_job}"
    );
    let delta_sum = delta_hits + delta_scene + delta_peer;
    assert!(
        delta_sum.abs_diff(payload) <= 256 * KIB,
        "{prop}: delta payload {delta_sum} diverged from cold payload {payload}: {delta_job}"
    );
    let final_map = scan_shared_cas_strict(&shared)
        .unwrap_or_else(|e| panic!("{prop}: final shared CAS not clean: {e}"));
    assert!(
        final_map.len() >= initial_map.len(),
        "{prop}: shared CAS chunk count shrank after delta"
    );
    let final_total: u64 = final_map.values().map(|v| v.len() as u64).sum();
    assert!(
        final_total > initial_total,
        "{prop}: delta chunk was not published into shared CAS ({final_total} <= {initial_total})"
    );

    let img_c = verify_frame(&out_c, 1, 64, 64, prop);
    let roi_a = img_a.roi_mean(0, 0, 64, 64);
    let roi_c = img_c.roi_mean(0, 0, 64, 64);
    assert!(
        roi_a[0] > roi_a[2] * 1.15 && roi_a[1] > 5.0,
        "{prop}: phase A pixel oracle expected red-tinted scene, got rgb {:.1},{:.1},{:.1}",
        roi_a[0],
        roi_a[1],
        roi_a[2]
    );
    assert!(
        roi_c[2] > roi_a[2] + 5.0 && roi_c[1] > 5.0,
        "{prop}: phase C pixel oracle expected blue-tinted scene, got rgb {:.1},{:.1},{:.1}",
        roi_c[0],
        roi_c[1],
        roi_c[2]
    );
    let delta_diff =
        image_diff(&img_a, &img_c).unwrap_or_else(|e| panic!("{prop}: image_diff: {e:#}"));
    assert!(
        delta_diff.mae > 0.5,
        "{prop}: linked texture delta did not change rendered pixels (mae={})",
        delta_diff.mae
    );
}

// ---------------------------------------------------------------------------
// P-BB-24D-04: concurrent identical blob transfers on shared and local CAS.
// ---------------------------------------------------------------------------

#[test]
fn p_bb_24d_04_concurrent_identical_blob_transfers_dedup_safely() {
    let prop = "P-BB-24-4";
    if require_cycles(prop).is_none() {
        return;
    }
    require_blood(prop);
    let mut cluster = FarmCluster::new("t24-p04-race", 3).expect("race cluster");
    let shared =
        make_shared_cas_dir(&cluster.home.sb.root, "shared-cas").expect("create shared cas dir");
    let shared_s = path_str(&shared);
    for idx in [0usize, 1usize] {
        cluster.workers[idx]
            .sb
            .extra_env
            .push(("BAKU_SHARED_CACHE_DIR".into(), shared_s.clone()));
    }
    let fx = write_linked_fixture(&mut cluster, "setup", prop, 1536, 0x24D0_0404);
    assert!(
        fx.green_bytes > 4 * MIB,
        "{prop}: noise texture too small ({} bytes)",
        fx.green_bytes
    );
    let wid0 = cluster.worker_ids[0].clone();
    let wid1 = cluster.worker_ids[1].clone();
    let wid2 = cluster.worker_ids[2].clone();

    // Phase A: two sessions stage the same large bundle concurrently on two
    // shared-CAS workers while every visible final chunk names its own bytes.
    cluster.pair_worker("race_a1", 0).expect("pair race_a1");
    cluster.pair_worker("race_a2", 1).expect("pair race_a2");
    cluster
        .wait_remote_workers_idle(BOOT_WAIT)
        .expect("idle race_a");
    open_blend(&cluster.home.sb, "race_a1", prop, &fx.shot_blend);
    open_blend(&cluster.home.sb, "race_a2", prop, &fx.shot_blend);
    let out_a1 = cluster.home.sb.path("race_a1_out");
    let out_a2 = cluster.home.sb.path("race_a2_out");
    let spec_a1 = RenderSpec {
        out: &out_a1,
        worker: Some(wid0.as_str()),
        frames: "1",
        width: 64,
        height: 64,
        samples: 1,
    };
    let spec_a2 = RenderSpec {
        out: &out_a2,
        worker: Some(wid1.as_str()),
        frames: "1",
        width: 64,
        height: 64,
        samples: 1,
    };
    let mut child_a1 = spawn_render(
        &cluster.home.sb,
        "race_a1",
        &spec_a1,
        "race_a1_render",
        prop,
    );
    let mut child_a2 = spawn_render(
        &cluster.home.sb,
        "race_a2",
        &spec_a2,
        "race_a2_render",
        prop,
    );
    let mut final_bad: Option<String> = None;
    let desc = format!("{prop}: concurrent race_a renders exit");
    let waited = wait_until(
        Duration::from_secs(120),
        Duration::from_millis(20),
        &desc,
        || {
            if let Err(err) = scan_shared_cas_active(&shared)
                && final_bad.is_none()
            {
                final_bad = Some(err);
            }
            child_a1.try_wait().is_some() && child_a2.try_wait().is_some()
        },
    );
    if let Err(e) = waited {
        child_a1.kill_group();
        child_a2.kill_group();
        panic!(
            "{prop}: {e:#}\nout1={}\nerr1={}\nout2={}\nerr2={}",
            child_a1.stdout_text(),
            child_a1.stderr_text(),
            child_a2.stdout_text(),
            child_a2.stderr_text()
        );
    }
    let ok_a1 = child_a1.try_wait().map(|s| s.success()).unwrap_or(false);
    let ok_a2 = child_a2.try_wait().map(|s| s.success()).unwrap_or(false);
    assert!(
        ok_a1 && ok_a2,
        "{prop}: concurrent shared-CAS renders failed: ok1={ok_a1} ok2={ok_a2}\nout1={}\nerr1={}\nout2={}\nerr2={}",
        child_a1.stdout_text(),
        child_a1.stderr_text(),
        child_a2.stdout_text(),
        child_a2.stderr_text()
    );
    assert!(
        final_bad.is_none(),
        "{prop}: shared CAS exposed an invalid or corrupt final chunk mid-transfer: {final_bad:?}"
    );
    let shared_map = wait_until_some(
        Duration::from_secs(10),
        Duration::from_millis(50),
        "shared CAS settles clean after concurrent renders",
        || {
            scan_shared_cas_strict(&shared)
                .ok()
                .filter(|m| !m.is_empty())
        },
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}"));
    assert!(
        shared_map.len() >= 4,
        "{prop}: shared CAS holds too few chunks: {}",
        shared_map.len()
    );
    let shared_total: u64 = shared_map.values().map(|v| v.len() as u64).sum();
    assert!(
        shared_total >= fx.green_bytes,
        "{prop}: shared CAS payload {shared_total} below texture bytes {}",
        fx.green_bytes
    );
    let job_a1 = wait_complete_job(&cluster.home, "race_a1", 1, prop);
    let job_a2 = wait_complete_job(&cluster.home, "race_a2", 1, prop);
    let payload_a1 = job_payload(&job_a1, prop);
    let payload_a2 = job_payload(&job_a2, prop);
    assert_scene_1x("race_a1 payload", payload_a1, fx.total_files, prop);
    assert_scene_1x("race_a2 payload", payload_a2, fx.total_files, prop);
    assert!(
        payload_a1.abs_diff(payload_a2) <= 4096,
        "{prop}: concurrent identical jobs report different bundle payloads ({payload_a1} vs {payload_a2})"
    );
    let home_a1 = job_u64(&job_a1, "home_scene_bytes_sent", prop);
    let home_a2 = job_u64(&job_a2, "home_scene_bytes_sent", prop);
    assert!(
        home_a1 <= payload_a1 && home_a2 <= payload_a2,
        "{prop}: job Home scene bytes exceeded bundle payload: a1={home_a1}/{payload_a1} a2={home_a2}/{payload_a2}"
    );
    assert!(
        home_a1 + home_a2 >= payload_a1,
        "{prop}: combined Home uploads {} fell below bundle payload {payload_a1}",
        home_a1 + home_a2
    );
    assert!(
        home_a1 + home_a2 <= 2 * payload_a1,
        "{prop}: combined Home uploads {} exceeded two bundle payloads {payload_a1}",
        home_a1 + home_a2
    );
    let img_a1 = verify_frame(&out_a1, 1, 64, 64, prop);
    let img_a2 = verify_frame(&out_a2, 1, 64, 64, prop);
    assert_parity_images(&img_a1, &img_a2, prop);

    // Warm follow-up on the first shared worker.
    cluster.pair_worker("race_a3", 0).expect("pair race_a3");
    cluster
        .wait_remote_workers_idle(BOOT_WAIT)
        .expect("idle race_a3");
    open_blend(&cluster.home.sb, "race_a3", prop, &fx.shot_blend);
    let out_a3 = cluster.home.sb.path("race_a3_out");
    let spec_a3 = RenderSpec {
        out: &out_a3,
        worker: Some(wid0.as_str()),
        frames: "1",
        width: 64,
        height: 64,
        samples: 1,
    };
    render_seq_ok(&cluster.home.sb, "race_a3", &spec_a3, prop);
    let job_a3 = wait_complete_job(&cluster.home, "race_a3", 1, prop);
    let warm_scene = job_u64(&job_a3, "home_scene_bytes_sent", prop);
    assert!(
        warm_scene <= 64 * KIB,
        "{prop}: warm shared-CAS worker re-uploaded scene bytes ({warm_scene}): {job_a3}"
    );
    assert_eq!(
        job_u64(&job_a3, "peer_bytes_transferred", prop),
        0,
        "{prop}: warm pinned render used peers: {job_a3}"
    );
    assert!(
        job_u64(&job_a3, "cache_hit_bytes", prop) >= fx.green_bytes,
        "{prop}: warm shared-CAS worker reported too few hits: {job_a3}"
    );
    assert!(
        job_payload(&job_a3, prop).abs_diff(payload_a1) <= 64 * KIB,
        "{prop}: warm job payload diverged from cold payload {payload_a1}: {job_a3}"
    );
    let img_a3 = verify_frame(&out_a3, 1, 64, 64, prop);
    assert_parity_images(&img_a1, &img_a3, prop);
    let shared_before_b = scan_shared_cas_strict(&shared)
        .unwrap_or_else(|e| panic!("{prop}: shared CAS dirty before phase B: {e}"));

    // Phase B: two sessions race on the same fresh local-only worker.
    cluster.pair_worker("race_b1", 2).expect("pair race_b1");
    cluster.pair_worker("race_b2", 2).expect("pair race_b2");
    cluster
        .wait_remote_workers_idle(BOOT_WAIT)
        .expect("idle race_b");
    open_blend(&cluster.home.sb, "race_b1", prop, &fx.shot_blend);
    open_blend(&cluster.home.sb, "race_b2", prop, &fx.shot_blend);
    let out_b1 = cluster.home.sb.path("race_b1_out");
    let out_b2 = cluster.home.sb.path("race_b2_out");
    let spec_b1 = RenderSpec {
        out: &out_b1,
        worker: Some(wid2.as_str()),
        frames: "1",
        width: 64,
        height: 64,
        samples: 1,
    };
    let spec_b2 = RenderSpec {
        out: &out_b2,
        worker: Some(wid2.as_str()),
        frames: "1",
        width: 64,
        height: 64,
        samples: 1,
    };
    let mut child_b1 = spawn_render(
        &cluster.home.sb,
        "race_b1",
        &spec_b1,
        "race_b1_render",
        prop,
    );
    let mut child_b2 = spawn_render(
        &cluster.home.sb,
        "race_b2",
        &spec_b2,
        "race_b2_render",
        prop,
    );
    wait_children_exit(
        &mut child_b1,
        &mut child_b2,
        "concurrent local-worker renders",
        prop,
    );
    let job_b1 = wait_complete_job(&cluster.home, "race_b1", 1, prop);
    let job_b2 = wait_complete_job(&cluster.home, "race_b2", 1, prop);
    for (label, job) in [("race_b1", &job_b1), ("race_b2", &job_b2)] {
        let sum = job_payload(job, prop);
        assert!(
            sum.abs_diff(payload_a1) <= 4096,
            "{prop}: {label} payload {sum} diverged from {payload_a1}: {job}"
        );
    }
    let b_home_1 = job_u64(&job_b1, "home_scene_bytes_sent", prop);
    let b_home_2 = job_u64(&job_b2, "home_scene_bytes_sent", prop);
    let uploader = if b_home_1 > 0 { &job_b1 } else { &job_b2 };
    let waiter = if b_home_1 > 0 { &job_b2 } else { &job_b1 };
    assert!(
        (b_home_1 > 0) ^ (b_home_2 > 0),
        "{prop}: exactly one concurrent local-worker job must upload the bundle (b1={b_home_1}, b2={b_home_2}): {job_b1} {job_b2}"
    );
    let uploader_scene = job_u64(uploader, "home_scene_bytes_sent", prop);
    assert_scene_1x(
        "local-worker uploader home_scene_bytes_sent",
        uploader_scene,
        fx.total_files,
        prop,
    );
    assert!(
        job_u64(waiter, "cache_hit_bytes", prop) >= fx.green_bytes,
        "{prop}: second local-worker job did not reuse local CAS: {waiter}"
    );
    assert!(
        (b_home_1 + b_home_2).abs_diff(payload_a1) <= 4096,
        "{prop}: combined local-worker Home uploads {} not equal to bundle payload {payload_a1}: {job_b1} {job_b2}",
        b_home_1 + b_home_2
    );
    let img_b1 = verify_frame(&out_b1, 1, 64, 64, prop);
    let img_b2 = verify_frame(&out_b2, 1, 64, 64, prop);
    assert_parity_images(&img_a1, &img_b1, prop);
    assert_parity_images(&img_a1, &img_b2, prop);
    assert_parity_images(&img_b1, &img_b2, prop);
    let shared_after_b = scan_shared_cas_strict(&shared)
        .unwrap_or_else(|e| panic!("{prop}: shared CAS dirty after phase B: {e}"));
    assert_eq!(
        shared_after_b, shared_before_b,
        "{prop}: local-only worker modified the shared CAS"
    );
}

// ---------------------------------------------------------------------------
// P-BB-24D-04: cache budget defaults, policy cap, env override, invalid values.
// ---------------------------------------------------------------------------

#[test]
fn p_bb_24d_04_cache_budget_dynamic_policy_and_env_override() {
    let prop = "P-BB-24-4";
    // (a) Default dynamic cache budget scales with free disk space and is not
    // capped at 32 GiB on large disks.
    let default_cluster = FarmCluster::new("t24-p04-budget-default", 1).expect("budget cluster");
    default_cluster
        .pair_all("budget_default", BOOT_WAIT)
        .expect("pair default budget");
    let default_wid = default_cluster.worker_ids[0].clone();
    let default_worker = &default_cluster.workers[0];
    let (default_status, default_budget) =
        wait_worker_local(default_worker, &default_wid, prop, 5000, |_| true);
    assert!(
        default_budget > 0,
        "{prop}: default cache budget missing: {default_status}"
    );
    let free_default = available_bytes(&default_worker.sb.state_dir);
    let pct70 = (free_default / 10) * 7;
    let headroom = free_default.saturating_sub(4 * GIB);
    assert!(
        default_budget <= pct70 + GIB,
        "{prop}: default cache budget {default_budget} exceeds 70% of free space {free_default}"
    );
    assert!(
        default_budget <= headroom + GIB,
        "{prop}: default cache budget {default_budget} leaves less than 4 GiB headroom (free={free_default})"
    );
    if free_default > 64 * GIB {
        assert!(
            default_budget > 32 * GIB,
            "{prop}: default cache budget {default_budget} is still capped at 32 GiB with {free_default} free"
        );
        assert!(
            default_budget >= pct70.saturating_sub(2 * GIB),
            "{prop}: default cache budget {default_budget} below 70% dynamic target {pct70} (free={free_default})"
        );
    }
    default_cluster
        .home
        .wait_status(
            BOOT_WAIT,
            "home worker row reports default cache budget",
            |st| {
                farm_worker(st, &default_wid).is_some_and(|row| {
                    row.get("cache_budget_bytes").and_then(Value::as_u64) == Some(default_budget)
                        && row
                            .get("cache_used_bytes")
                            .and_then(Value::as_u64)
                            .is_some_and(|used| used <= default_budget)
                })
            },
        )
        .unwrap_or_else(|e| panic!("{prop}: {e:#}"));

    // (b) Policy cache_budget_gb cap.
    let mut cap_cluster = FarmCluster::with_config(
        "t24-p04-budget-cap",
        1,
        json!({ "loopback": true, "device": "CPU", "cache_budget_gb": 1 }),
        None,
    )
    .expect("cap cluster");
    cap_cluster
        .pair_all("budget_cap", BOOT_WAIT)
        .expect("pair cap budget");
    let wid = cap_cluster.worker_ids[0].clone();
    let (cap_status, cap_budget) =
        wait_worker_local(&cap_cluster.workers[0], &wid, prop, 5000, |_| true);
    let free_cap = available_bytes(&cap_cluster.workers[0].sb.state_dir);
    if free_cap > 6 * GIB {
        assert_eq!(
            cap_budget, GIB,
            "{prop}: policy cache_budget_gb=1 did not cap budget: {cap_status}"
        );
    } else {
        assert!(
            cap_budget > 0 && cap_budget <= GIB,
            "{prop}: policy cap budget {cap_budget} out of bounds with {free_cap} free: {cap_status}"
        );
    }
    cap_cluster
        .home
        .wait_status(
            BOOT_WAIT,
            "home worker row reports policy cache budget",
            |st| {
                farm_worker(st, &wid).is_some_and(|row| {
                    row.get("cache_budget_bytes").and_then(Value::as_u64) == Some(cap_budget)
                        && row
                            .get("cache_used_bytes")
                            .and_then(Value::as_u64)
                            .is_some_and(|used| used <= cap_budget)
                })
            },
        )
        .unwrap_or_else(|e| panic!("{prop}: {e:#}"));

    // (c) BAKU_FARM_CACHE_GB overrides the policy cap after a broker restart.
    let old_age = cap_cluster.workers[0]
        .status()
        .ok()
        .and_then(|st| st.pointer("/farm/age_ms").and_then(Value::as_u64))
        .unwrap_or(0);
    let killed = cap_cluster.workers[0].kill_broker(libc::SIGKILL);
    assert!(
        !killed.is_empty(),
        "{prop}: expected a live worker broker to restart"
    );
    wait_worker_not_idle(&cap_cluster.home, &wid, Duration::from_secs(15), prop);
    wait_until(
        Duration::from_secs(10),
        Duration::from_millis(50),
        "worker-local snapshot ages before restart",
        || {
            cap_cluster.workers[0]
                .status()
                .ok()
                .and_then(|st| st.pointer("/farm/age_ms").and_then(Value::as_u64))
                .is_some_and(|age| age > old_age + 2000)
        },
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}"));
    cap_cluster.workers[0]
        .sb
        .extra_env
        .retain(|(key, _)| key != "BAKU_FARM_CACHE_GB");
    cap_cluster.workers[0]
        .sb
        .extra_env
        .push(("BAKU_FARM_CACHE_GB".into(), "2".into()));
    cap_cluster.workers[0]
        .resume_worker(&[])
        .expect("resume worker with env budget");
    cap_cluster
        .wait_remote_workers_idle(BOOT_WAIT)
        .expect("worker reconnects after budget restart");
    let (env_status, env_budget) =
        wait_worker_local(&cap_cluster.workers[0], &wid, prop, 1000, |_| true);
    let free_env = available_bytes(&cap_cluster.workers[0].sb.state_dir);
    if free_env > 8 * GIB {
        assert_eq!(
            env_budget,
            2 * GIB,
            "{prop}: BAKU_FARM_CACHE_GB=2 did not override policy budget 1 GiB: {env_status}"
        );
        assert!(
            env_budget > cap_budget,
            "{prop}: env budget {env_budget} did not exceed policy budget {cap_budget}"
        );
    } else {
        assert!(
            env_budget > 0 && env_budget <= 2 * GIB,
            "{prop}: env budget {env_budget} out of bounds with {free_env} free: {env_status}"
        );
    }
    assert!(
        env_status
            .pointer("/farm/jobs")
            .and_then(Value::as_array)
            .is_some_and(Vec::is_empty),
        "{prop}: restarted idle worker reported jobs: {env_status}"
    );
    assert_eq!(
        worker_metric(&env_status, &wid, "home_bytes_sent", prop),
        0,
        "{prop}: restarted idle worker carried Home byte counters: {env_status}"
    );
    assert_eq!(
        worker_metric(&env_status, &wid, "cache_hit_bytes", prop),
        0,
        "{prop}: restarted idle worker carried cache hit counters: {env_status}"
    );
    assert_eq!(
        worker_metric(&env_status, &wid, "peer_bytes_transferred", prop),
        0,
        "{prop}: restarted idle worker carried peer counters: {env_status}"
    );
    cap_cluster
        .home
        .wait_status(
            BOOT_WAIT,
            "home worker row reports env cache budget",
            |st| {
                farm_worker(st, &wid).is_some_and(|row| {
                    row.get("cache_budget_bytes").and_then(Value::as_u64) == Some(env_budget)
                        && row
                            .get("cache_used_bytes")
                            .and_then(Value::as_u64)
                            .is_some_and(|used| used <= env_budget)
                })
            },
        )
        .unwrap_or_else(|e| panic!("{prop}: {e:#}"));

    // (d) Invalid env and policy values fail fast without leaving a broker.
    kill_broker_hard(&cap_cluster.workers[0], prop);
    for bad in ["0", "2049", "1.5", "abc"] {
        let out = run_worker_resume_with_env(
            &cap_cluster.workers[0],
            Some(("BAKU_FARM_CACHE_GB", bad)),
            prop,
        );
        assert_eq!(
            out.code,
            Some(1),
            "{prop}: invalid BAKU_FARM_CACHE_GB={bad} must exit 1: {}",
            out.summary()
        );
        assert!(
            out.stderr.contains("invalid BAKU_FARM_CACHE_GB")
                || out
                    .stderr
                    .contains("farm cache budget must be 1..=2048 GiB"),
            "{prop}: invalid BAKU_FARM_CACHE_GB={bad} missing diagnostic: {}",
            out.summary()
        );
        wait_until(
            Duration::from_secs(5),
            Duration::from_millis(25),
            "no worker broker after invalid cache env",
            || cap_cluster.workers[0].broker_pids().is_empty(),
        )
        .unwrap_or_else(|e| panic!("{prop}: BAKU_FARM_CACHE_GB={bad}: {e:#}"));
    }
    cap_cluster.workers[0]
        .sb
        .extra_env
        .retain(|(key, _)| key != "BAKU_FARM_CACHE_GB");
    cap_cluster.workers[0]
        .sb
        .write_farm_policy(&json!({
            "loopback": true,
            "device": "CPU",
            "cache_budget_gb": 0,
        }))
        .expect("write invalid cache budget policy");
    let out = run_worker_resume_with_env(&cap_cluster.workers[0], None, prop);
    assert_eq!(
        out.code,
        Some(1),
        "{prop}: policy cache_budget_gb=0 must exit 1: {}",
        out.summary()
    );
    assert!(
        out.stderr
            .contains("farm cache budget must be 1..=2048 GiB"),
        "{prop}: policy cache_budget_gb=0 missing diagnostic: {}",
        out.summary()
    );
    wait_until(
        Duration::from_secs(5),
        Duration::from_millis(25),
        "no worker broker after invalid cache policy",
        || cap_cluster.workers[0].broker_pids().is_empty(),
    )
    .unwrap_or_else(|e| panic!("{prop}: invalid cache policy: {e:#}"));
}

// ---------------------------------------------------------------------------
// P-BB-24D-04: PBT warm worker zero re-upload across frame subsets/sessions.
// ---------------------------------------------------------------------------

#[test]
fn p_bb_24d_04_pbt_warm_worker_zero_reupload() {
    let prop = "P-BB-24-4";
    if require_cycles(prop).is_none() {
        return;
    }
    require_blood(prop);
    let mut cluster = FarmCluster::new("t24-p04-pbt", 2).expect("pbt cluster");
    let fx = write_linked_fixture(&mut cluster, "pbt_setup", prop, 1024, 0x24D0_0406);
    assert!(
        fx.green_bytes > 1_500_000,
        "{prop}: noise texture too small ({} bytes)",
        fx.green_bytes
    );
    let wids = [cluster.worker_ids[0].clone(), cluster.worker_ids[1].clone()];
    let mut payloads = Vec::new();
    let mut baseline: Option<ImageStats> = None;
    for (idx, session, out_tag) in [
        (0usize, "pbt_c0", "pbt_cold0"),
        (1usize, "pbt_c1", "pbt_cold1"),
    ] {
        cluster
            .pair_worker(session, idx)
            .expect("pair cold session");
        cluster
            .wait_remote_workers_idle(BOOT_WAIT)
            .expect("cold worker idle");
        open_blend(&cluster.home.sb, session, prop, &fx.shot_blend);
        let out = cluster.home.sb.path(out_tag);
        let spec = RenderSpec {
            out: &out,
            worker: Some(wids[idx].as_str()),
            frames: "1",
            width: 64,
            height: 64,
            samples: 1,
        };
        render_seq_ok(&cluster.home.sb, session, &spec, prop);
        let job = wait_complete_job(&cluster.home, session, 1, prop);
        let home_scene = job_u64(&job, "home_scene_bytes_sent", prop);
        let hits = job_u64(&job, "cache_hit_bytes", prop);
        let peer = job_u64(&job, "peer_bytes_transferred", prop);
        assert!(
            home_scene >= fx.green_bytes,
            "{prop}: cold warm-up upload {home_scene} below texture bytes {}: {job}",
            fx.green_bytes
        );
        assert_scene_1x(
            "cold warm-up payload",
            hits + home_scene + peer,
            fx.total_files,
            prop,
        );
        assert!(
            hits <= 64 * KIB,
            "{prop}: cold warm-up reported large cache hits: {job}"
        );
        assert_eq!(peer, 0, "{prop}: cold pinned warm-up used peers: {job}");
        payloads.push(hits + home_scene + peer);
        let img = verify_frame(&out, 1, 64, 64, prop);
        if let Some(base) = &baseline {
            assert_parity_images(base, &img, prop);
        } else {
            baseline = Some(img);
        }
    }
    assert!(
        payloads[0].abs_diff(payloads[1]) <= 4096,
        "{prop}: cold warm-up payloads diverged: {payloads:?}"
    );
    let payload = payloads[0];
    let ref_img = baseline.expect("baseline frame");
    let mut trial = 0u32;
    bb_property(
        prop,
        4,
        gens::vec(
            gens::tuple((gens::u8_range(0..=1), gens::u8_range(1..=3))),
            1..=2,
        ),
        |_cx, ops| {
            for (which, frames) in ops {
                trial += 1;
                let idx = usize::from(which % 2);
                let session = format!("pbt_w{trial}");
                cluster
                    .pair_worker(&session, idx)
                    .unwrap_or_else(|e| panic!("{prop}: pair {session}: {e:#}"));
                cluster
                    .wait_remote_workers_idle(BOOT_WAIT)
                    .unwrap_or_else(|e| panic!("{prop}: warm worker idle: {e:#}"));
                open_blend(&cluster.home.sb, &session, prop, &fx.shot_blend);
                let frame_count = u64::from(frames);
                let frames_vec: Vec<i32> = (1..=i32::from(frames)).collect();
                let frames_str = frame_list(&frames_vec);
                let out = cluster.home.sb.path(format!("pbt_warm_{trial}"));
                let spec = RenderSpec {
                    out: &out,
                    worker: Some(wids[idx].as_str()),
                    frames: &frames_str,
                    width: 64,
                    height: 64,
                    samples: 1,
                };
                render_seq_ok(&cluster.home.sb, &session, &spec, prop);
                let job = wait_complete_job(&cluster.home, &session, frame_count, prop);
                let home_scene = job
                    .get("home_scene_bytes_sent")
                    .and_then(Value::as_u64)
                    .unwrap_or(u64::MAX);
                prop_assert_eq!(
                    home_scene,
                    0,
                    "P-BB-24-4: warm worker re-uploaded scene bytes (worker={idx}, frames={frames})"
                );
                let home_bytes = job
                    .get("home_bytes_sent")
                    .and_then(Value::as_u64)
                    .unwrap_or(u64::MAX);
                prop_assert!(
                    home_bytes <= 64 * KIB,
                    "P-BB-24-4: warm render sent non-descriptor Home bytes {home_bytes}"
                );
                let peer = job
                    .get("peer_bytes_transferred")
                    .and_then(Value::as_u64)
                    .unwrap_or(u64::MAX);
                prop_assert_eq!(
                    peer,
                    0,
                    "P-BB-24-4: pinned warm render transferred peer bytes"
                );
                let hits = job
                    .get("cache_hit_bytes")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                prop_assert!(
                    hits > 0 && hits >= fx.green_bytes,
                    "P-BB-24-4: warm render cache_hit_bytes {hits} below texture bytes {}",
                    fx.green_bytes
                );
                let total = job_u64(&job, "total", prop);
                prop_assert_eq!(total, frame_count, "P-BB-24-4: warm job total mismatch");
                let verified = job_u64(&job, "verified", prop);
                prop_assert_eq!(
                    verified,
                    frame_count,
                    "P-BB-24-4: warm job verified mismatch"
                );
                prop_assert_eq!(
                    job_lane_verified(&job, &wids[idx]),
                    Some(frame_count),
                    "P-BB-24-4: warm worker lane verified mismatch"
                );
                let sum = hits + home_scene + peer;
                prop_assert!(
                    sum.abs_diff(payload) <= 64 * KIB,
                    "P-BB-24-4: warm render payload {sum} diverged from baseline {payload}"
                );
                for frame in 1..=i32::from(frames) {
                    let img = verify_frame(&out, frame, 64, 64, prop);
                    if frame == 1 {
                        let diff = image_diff(&ref_img, &img)
                            .unwrap_or_else(|e| panic!("{prop}: image_diff: {e:#}"));
                        prop_assert!(
                            diff.mae <= 2.0 && diff.max_err <= 32,
                            "P-BB-24-4: warm render pixels diverged: mae={} max_err={}",
                            diff.mae,
                            diff.max_err
                        );
                    }
                }
            }
        },
    )
    .check();
}
