//! M-BB-24-1: stateful Farm CAS sync model over a real paired LAN cluster
//! (home + worker + shared CAS). Drives cold/warm pinned-worker renders,
//! shared-CAS chunk validation, status snapshots, and output pixel oracles.

use ba_tear_bb::oracles::{image_diff, read_image};
use ba_tear_bb::{AppTest, Choice, Ctx, FarmCluster, Sandbox, gpu_enabled, test, wait_until_some};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tear_host::{ErasedTest, Failure, TestInfo, g};

const BUG: &str = "partial-cas-visible";
const PROP: &str = "M-BB-24-1";
const WAIT: Duration = Duration::from_secs(60);

const CUBE_SCENE_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    s.frame_range(1i32, 2i32)?
    let m = s.material("RedMat", baku.pbr(0.8, 0.1, 0.1, 0.0, 0.5))?
    let _ = s.box("Box", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.5)?.mat(m)?
    let _ = s.light(baku.point(500.0, 0.1).at(2.0, -2.0, 3.0))?
    s.sky(0.15, 0.15, 0.18)?
    s.shot(baku.Shot { frame: 1u32, name: "Main", camera: baku.camera(50.0).at(3.0, -3.0, 2.5).look_at(0.0, 0.0, 0.5) })?
}
"#;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct ModelState {
    renders: u32,
    warm_renders: u32,
    status_queries: u32,
    chunk_lists: u32,
    output_reads: u32,
    cold_input: u64,
    expect_cache_hit: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
enum Op {
    Warm { slot: i64 },
    QueryStatus,
    ListChunks,
    ReadOutputs,
}

struct App {
    cluster: FarmCluster,
    session: String,
    worker_id: String,
    shared: PathBuf,
    cold_out: PathBuf,
    out_dirs: Vec<PathBuf>,
    latest_job: Option<Value>,
    latest_status: Option<Value>,
    latest_chunk_count: Option<usize>,
}

struct FarmCasSyncModel;

fn pstr(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

fn walk_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if entry.file_type().is_ok_and(|t| t.is_dir()) {
            walk_files(&path, out);
        } else {
            out.push(path);
        }
    }
}

fn check_shared_cas(root: &Path) -> Result<BTreeMap<String, Vec<u8>>, String> {
    let mut files = Vec::new();
    walk_files(root, &mut files);
    let mut map = BTreeMap::new();
    for path in files {
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_owned();
        if name.starts_with(".tmp.") {
            return Err(format!("orphan shared CAS temp file {}", path.display()));
        }
        if !name.ends_with(".chunk") {
            continue;
        }
        let stem = name.trim_end_matches(".chunk");
        if stem.len() != 64 || !stem.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!("invalid shared CAS chunk name {name}"));
        }
        let bytes = fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let actual = blake3::hash(&bytes).to_hex().to_string();
        if actual != stem {
            return Err(format!(
                "shared CAS chunk {} BLAKE3 mismatch: name {stem}, bytes {actual}",
                path.display()
            ));
        }
        let bucket = path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("");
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

fn wait_shared_settled(root: &Path, prop: &str) -> Result<BTreeMap<String, Vec<u8>>, Failure> {
    let mut last_len = usize::MAX;
    let mut stable = 0u32;
    wait_until_some(
        Duration::from_secs(30),
        Duration::from_millis(25),
        &format!("{prop}: shared CAS publication settles"),
        || {
            let Ok(map) = check_shared_cas(root) else {
                stable = 0;
                last_len = usize::MAX;
                return None;
            };
            if map.is_empty() {
                stable = 0;
                last_len = 0;
                return None;
            }
            if map.len() == last_len {
                stable += 1;
            } else {
                last_len = map.len();
                stable = 0;
            }
            (stable >= 2).then_some(map)
        },
    )
    .map_err(|e| Failure::assert(format!("{prop}@cas-settle"), format!("{e:#}")))
}

fn inject_partial_chunk(shared: &Path) -> Result<(), Failure> {
    let bucket = shared.join("00");
    fs::create_dir_all(&bucket).map_err(|e| Failure::assert(format!("{PROP}@bug-inject"), e.to_string()))?;
    let name = format!("{}.chunk", "0".repeat(64));
    fs::write(bucket.join(name), b"partial-broken-chunk")
        .map_err(|e| Failure::assert(format!("{PROP}@bug-inject"), e.to_string()))
}

fn wait_complete_jobs(home: &ba_tear_bb::FarmNode, session: &str, min: usize) -> Result<Vec<Value>, Failure> {
    let session_owned = session.to_owned();
    let status = home
        .wait_status(WAIT, "complete job", |st| {
            st.pointer("/farm/jobs")
                .and_then(Value::as_array)
                .is_some_and(|jobs| {
                    jobs.iter()
                        .filter(|j| {
                            j.get("session").and_then(Value::as_str) == Some(session_owned.as_str())
                                && j.get("stage").and_then(Value::as_str) == Some("complete")
                                && j.get("verified") == j.get("total")
                                && j.get("total").and_then(Value::as_u64).is_some_and(|t| t >= 2)
                        })
                        .count()
                        >= min
                })
        })
        .map_err(|e| Failure::assert(format!("{PROP}@job-wait"), format!("{e:#}")))?;
    Ok(status
        .pointer("/farm/jobs")
        .and_then(Value::as_array)
        .map(|jobs| {
            jobs.iter()
                .filter(|j| {
                    j.get("session").and_then(Value::as_str) == Some(session_owned.as_str())
                        && j.get("stage").and_then(Value::as_str) == Some("complete")
                        && j.get("verified") == j.get("total")
                        && j.get("total").and_then(Value::as_u64).is_some_and(|t| t >= 2)
                })
                .cloned()
                .collect()
        })
        .unwrap_or_default())
}

fn render_pinned(
    sb: &Sandbox,
    session: &str,
    wid: &str,
    out: &Path,
) -> Result<Value, Failure> {
    let out_s = pstr(out);
    let out_cmd = sb
        .ba_session(
            session,
            &[
                "render.sequence",
                "--out_dir",
                out_s.as_str(),
                "--frames",
                "1,2",
                "--engine",
                "CYCLES",
                "--device",
                "CPU",
                "--width",
                "128",
                "--height",
                "128",
                "--samples",
                "1",
                "--farm-calibration",
                "off",
                "--worker",
                wid,
            ],
        )
        .map_err(|e| Failure::assert(format!("{PROP}@render-spawn"), format!("{e:#}")))?;
    out_cmd
        .expect_ok(PROP)
        .map_err(|f| Failure::assert(format!("{PROP}@render-exit"), f.message))?;
    out_cmd.result().map_err(|e| {
        Failure::assert(format!("{PROP}@render-json"), format!("{e:#}"))
    })
}

fn frame_path(out: &Path, frame: u32) -> PathBuf {
    out.join(format!("frame_{frame:04}.png"))
}

impl AppTest for FarmCasSyncModel {
    type App = App;
    type Action = Op;
    type Reply = Value;
    type State = ModelState;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "bb_t24_farm_cas_sync".into(),
            description: Some(
                "Farm CAS sync: cold/warm dedup, shared CAS atomicity, status and pixel oracles"
                    .into(),
            ),
            max_steps: Some(4),
            bug: Some(BUG.into()),
            ..Default::default()
        }
    }

    fn open(&self, ctx: &mut Ctx<Self::State>) -> Result<Self::App, Failure> {
        let bins = ba_tear_bb::Bins::locate()
            .map_err(|e| Failure::assert(format!("{PROP}@bins"), format!("{e:#}")))?;
        if bins.cycles_worker.is_none() {
            return Err(Failure::assert(
                format!("{PROP}@cycles"),
                "ba-cycles-worker is required for the farm CAS sync model",
            ));
        }
        let mut cluster = FarmCluster::new("bb-t24-mbt", 1)
            .map_err(|e| Failure::assert(format!("{PROP}@cluster"), format!("{e:#}")))?;
        let shared = cluster.home.sb.root.join("mbt-shared-cas");
        fs::create_dir_all(&shared)
            .map_err(|e| Failure::assert(format!("{PROP}@shared"), e.to_string()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&shared, fs::Permissions::from_mode(0o700));
        }
        cluster.workers[0].sb.extra_env.push((
            "BAKU_SHARED_CACHE_DIR".into(),
            pstr(&shared),
        ));
        cluster
            .pair_all("sync", WAIT)
            .map_err(|e| Failure::assert(format!("{PROP}@pair"), format!("{e:#}")))?;
        let script_path = cluster.home.sb.path("scene.blood");
        fs::write(&script_path, CUBE_SCENE_BLOOD.as_bytes())
            .map_err(|e| Failure::assert(format!("{PROP}@scene-write"), e.to_string()))?;
        let run_out = cluster
            .home
            .sb
            .run_blood_file("sync", &script_path, &["--no-qa"])
            .map_err(|e| Failure::assert(format!("{PROP}@scene-spawn"), format!("{e:#}")))?;
        run_out
            .expect_ok(PROP)
            .map_err(|f| Failure::assert(format!("{PROP}@scene-run"), f.message))?;
        let wid = cluster.worker_ids[0].clone();
        let cold_out = cluster.home.sb.path("cold");
        let _ = render_pinned(&cluster.home.sb, "sync", &wid, &cold_out)?;
        let jobs = wait_complete_jobs(&cluster.home, "sync", 1)?;
        let cold_job = jobs[0].clone();
        let cold_input = cold_job
            .get("home_bytes_sent")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        if cold_input == 0 {
            return Err(Failure::assert(
                format!("{PROP}@cold-upload"),
                format!("cold job reported no Home upload: {cold_job}"),
            ));
        }
        let _ = wait_shared_settled(&shared, PROP)?;
        if ctx.bug(BUG) {
            inject_partial_chunk(&shared)?;
        }
        ctx.state.renders = 1;
        ctx.state.cold_input = cold_input;
        ctx.state.expect_cache_hit = false;
        Ok(App {
            cluster,
            session: "sync".into(),
            worker_id: wid,
            shared,
            out_dirs: vec![cold_out.clone()],
            cold_out,
            latest_job: Some(cold_job),
            latest_status: None,
            latest_chunk_count: None,
        })
    }

    fn choices(&self, _app: &Self::App, _ctx: &Ctx<Self::State>) -> Vec<Choice<Self::Action>> {
        vec![
            Choice::generated(
                "Warm",
                g::object([
                    ("op", g::constant("Warm")),
                    ("slot", g::int(0, 5)),
                ]),
            )
            .weight(6),
            Choice::exact(Op::QueryStatus).weight(4),
            Choice::exact(Op::ListChunks).weight(3),
            Choice::exact(Op::ReadOutputs).weight(3),
        ]
    }

    fn act(&self, app: &mut App, action: Op, ctx: &mut Ctx<Self::State>) -> Result<Self::Reply, Failure> {
        match action {
            Op::Warm { slot } => {
                let out = app.cluster.home.sb.path(format!(
                    "warm_{}_{}",
                    ctx.state.renders, slot
                ));
                let reply = render_pinned(
                    &app.cluster.home.sb,
                    &app.session,
                    &app.worker_id,
                    &out,
                )?;
                let next = ctx.state.renders as usize + 1;
                let jobs = wait_complete_jobs(&app.cluster.home, &app.session, next)?;
                app.latest_job = Some(jobs[0].clone());
                let _ = wait_shared_settled(&app.shared, PROP)?;
                if ctx.bug(BUG) {
                    inject_partial_chunk(&app.shared)?;
                }
                ctx.state.warm_renders += 1;
                ctx.state.renders += 1;
                ctx.state.expect_cache_hit = true;
                app.out_dirs.push(out);
                Ok(reply)
            }
            Op::QueryStatus => {
                let status = app
                    .cluster
                    .home
                    .status()
                    .map_err(|e| Failure::assert(format!("{PROP}@status"), format!("{e:#}")))?;
                ctx.state.status_queries += 1;
                app.latest_status = Some(status.clone());
                Ok(status)
            }
            Op::ListChunks => {
                let mut files = Vec::new();
                walk_files(&app.shared, &mut files);
                let chunks: Vec<String> = files
                    .iter()
                    .filter_map(|p| p.file_name().and_then(|s| s.to_str()).map(str::to_owned))
                    .filter(|n| n.ends_with(".chunk"))
                    .collect();
                ctx.state.chunk_lists += 1;
                app.latest_chunk_count = Some(chunks.len());
                Ok(json!({ "count": chunks.len(), "chunks": chunks }))
            }
            Op::ReadOutputs => {
                let latest = app
                    .out_dirs
                    .last()
                    .cloned()
                    .unwrap_or_else(|| app.cold_out.clone());
                ctx.state.output_reads += 1;
                let mut frames = Vec::new();
                for frame in [1u32, 2] {
                    let path = frame_path(&latest, frame);
                    if let Ok(stats) = read_image(&path) {
                        frames.push(json!({
                            "frame": frame,
                            "width": stats.width,
                            "height": stats.height,
                            "non_black_frac": stats.non_black_frac,
                            "mean_luma": stats.mean_luma,
                        }));
                    }
                }
                Ok(json!({ "out": pstr(&latest), "frames": frames }))
            }
        }
    }

    fn check(&self, app: &App, ctx: &Ctx<Self::State>) -> Result<(), Failure> {
        check_shared_cas(&app.shared).map_err(|e| {
            Failure::assert(format!("{PROP}@cas-atomicity"), e)
        })?;
        if app.out_dirs.len() != ctx.state.renders as usize {
            return Err(Failure::mismatch(
                format!("{PROP}@outputs-count"),
                ctx.state.renders,
                app.out_dirs.len(),
            ));
        }
        let latest = app
            .out_dirs
            .last()
            .unwrap_or(&app.cold_out);
        for frame in [1u32, 2] {
            let cold_path = frame_path(&app.cold_out, frame);
            let latest_path = frame_path(latest, frame);
            let cold = read_image(&cold_path).map_err(|e| {
                Failure::assert(format!("{PROP}@reference-frame"), format!("{e:#}"))
            })?;
            let current = read_image(&latest_path).map_err(|e| {
                Failure::assert(
                    format!("{PROP}@output-oracle"),
                    format!("frame {frame} missing/bad: {e:#}"),
                )
            })?;
            if (current.width, current.height) != (128, 128)
                || current.non_black_frac <= 0.05
            {
                return Err(Failure::assert(
                    format!("{PROP}@output-oracle"),
                    format!(
                        "frame {frame} invalid geometry/blank: {}x{} non_black={}",
                        current.width, current.height, current.non_black_frac
                    ),
                ));
            }
            let diff = image_diff(&cold, &current).map_err(|e| {
                Failure::assert(format!("{PROP}@output-oracle"), format!("{e:#}"))
            })?;
            if diff.mae > 2.0 || diff.max_err > 32 {
                return Err(Failure::assert(
                    format!("{PROP}@output-oracle"),
                    format!(
                        "frame {frame} pixels diverged: MAE={} max={}",
                        diff.mae, diff.max_err
                    ),
                ));
            }
        }
        if ctx.state.expect_cache_hit || ctx.state.warm_renders > 0 {
            let Some(job) = &app.latest_job else {
                return Err(Failure::assert(
                    format!("{PROP}@warm-cache-hit"),
                    "warm render has no job observation",
                ));
            };
            let hits = job.get("cache_hit_bytes").and_then(Value::as_u64).unwrap_or(0);
            let input = job.get("home_bytes_sent").and_then(Value::as_u64).unwrap_or(u64::MAX);
            if hits == 0 {
                return Err(Failure::assert(
                    format!("{PROP}@warm-cache-hit"),
                    format!("warm job reported no cache_hit_bytes: {job}"),
                ));
            }
            if input >= ctx.state.cold_input {
                return Err(Failure::assert(
                    format!("{PROP}@single-upload"),
                    format!(
                        "warm Home upload {input} not below cold {}: {job}",
                        ctx.state.cold_input
                    ),
                ));
            }
        }
        if let Some(status) = &app.latest_status
            && (status.pointer("/farm/role").and_then(Value::as_str) != Some("home")
                || status.pointer("/farm/stale").and_then(Value::as_bool) != Some(false))
        {
            return Err(Failure::assert(
                format!("{PROP}@status-contract"),
                format!("status snapshot invalid/stale: {status}"),
            ));
        }
        if let Some(status) = &app.latest_status {
            let has_worker = status
                .pointer("/farm/workers")
                .and_then(Value::as_array)
                .is_some_and(|rows| {
                    rows.iter().any(|w| {
                        w.get("id").and_then(Value::as_str) == Some(app.worker_id.as_str())
                    })
                });
            if !has_worker {
                return Err(Failure::assert(
                    format!("{PROP}@status-contract"),
                    format!("status snapshot omits worker {}: {status}", app.worker_id),
                ));
            }
        }
        if let Some(expected) = app.latest_chunk_count {
            let mut files = Vec::new();
            walk_files(&app.shared, &mut files);
            let actual = files
                .iter()
                .filter(|p| {
                    p.file_name()
                        .and_then(|s| s.to_str())
                        .is_some_and(|n| n.ends_with(".chunk"))
                })
                .count();
            if actual != expected {
                return Err(Failure::mismatch(
                    format!("{PROP}@chunk-list"),
                    expected,
                    actual,
                ));
            }
        }
        Ok(())
    }
}

pub fn tests() -> Vec<Box<dyn ErasedTest>> {
    if gpu_enabled() {
        return Vec::new();
    }
    vec![test(FarmCasSyncModel)]
}
