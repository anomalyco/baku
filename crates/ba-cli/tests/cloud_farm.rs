//! Ignored, local-only cloud lifecycle and CPU farm proof. Build the script/farm
//! daemon and test-hooks CLI side by side, then run:
//!
//! ```text
//! cargo test -p ba-cli --features test-hooks --test cloud_farm -- --ignored --nocapture --test-threads=1
//! ```
//!
//! BAKU_CLOUD_BIN overrides the workspace target/debug directory. The HTTP
//! server replaces only the vendor; CLI, disk ledger, watcher, admin IPC, iroh,
//! sandbox admission, Cycles, verification and publication are real.
#![cfg(all(feature = "farm", feature = "test-hooks"))]

#[path = "cloud_farm/mock.rs"]
mod mock;
#[path = "cloud_farm/process.rs"]
mod process;
#[path = "cloud_farm/providers.rs"]
mod providers;

use anyhow::{Context, Result, ensure};
use mock::Server;
use process::{KEY, Node, run};
use providers::{Api, IMAGE};
use serde_json::{Value, json};
use std::{
    env,
    path::{Path, PathBuf},
    process::Command,
    thread,
    time::{Duration, Instant},
};

const FRAMES: u64 = 24;
const CUSTOM: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/src/cloud/providers/custom.json"
);
const DOWN: &[&str] = &["farm", "down", "--provider", "lab"];
const RECONCILE: &[&str] = &["farm", "reconcile", "--provider", "lab"];

fn until(seconds: u64, message: &str, mut ready: impl FnMut() -> Result<bool>) -> Result<()> {
    let start = Instant::now();
    while !ready()? {
        ensure!(
            start.elapsed() < Duration::from_secs(seconds),
            "timeout: {message}"
        );
        thread::sleep(Duration::from_millis(100));
    }
    Ok(())
}

struct Trial {
    home: Node,
    api: Api,
    server: Server,
}

impl Trial {
    fn new(api: Api) -> Result<Self> {
        let trial = Self {
            home: Node::new()?,
            api,
            server: Server::start(api, 0)?,
        };
        let mut args = vec![
            "farm",
            "provider",
            "add",
            "lab",
            "--api-key-env",
            "BAKU_MOCK_API_KEY",
            "--image",
            IMAGE,
            "--funding-project",
            "isolated",
            "--funding-cap-usd",
            "50",
            "--sandbox-ready",
            "--namespace",
            "isolated",
            "--max-instances",
            "2",
        ];
        if api == Api::Custom {
            args.extend(["--file", CUSTOM, "--origin", "https://gateway.example.com"]);
        } else {
            args.extend(["--builtin", api.name()]);
        }
        trial.ok(&args)?;
        Ok(trial)
    }

    fn command(&self, args: &[&str]) -> Command {
        let mut cmd = self.home.command("ba");
        cmd.env("BAKU_FARM_MOCK_HTTP", self.server.addr.to_string())
            .env("BAKU_FARM_ASSET_ROOT", self.home.path().join("studio"))
            .env("BAKU_MOCK_API_KEY", KEY)
            .args(["--session", "film"])
            .args(args);
        cmd
    }

    fn invoke(&self, args: &[&str], success: bool) -> Result<Value> {
        let result = run(&mut self.command(args), success, 150, || {
            self.server.counts().map(|_| ())
        });
        self.server.counts()?;
        result.with_context(|| format!("{}: {}", self.api.name(), args[0]))
    }

    fn ok(&self, args: &[&str]) -> Result<Value> {
        self.invoke(args, true)
    }

    fn up(&self, warm: &str, success: bool) -> Result<Value> {
        self.invoke(
            &[
                "farm",
                "up",
                "--provider",
                "lab",
                "--preset",
                self.api.preset(),
                "--count",
                "1",
                "--keep-warm",
                warm,
            ],
            success,
        )
    }

    fn status(&self) -> Result<Value> {
        let value = self.ok(&["farm", "status", "--provider", "lab"])?;
        ensure!(
            value["provider"] == "lab" && value["instances"].is_array(),
            "missing cloud ledger"
        );
        Ok(value)
    }

    fn wait_deleted(&self, n: usize) -> Result<()> {
        // Only observe the server. A reconcile/down here could hide a dead watcher.
        until(35, "watcher did not confirm termination", || {
            let counts = self.server.counts()?;
            Ok(counts.deletes == n && counts.confirmed >= n)
        })?;
        let status = self.status()?;
        ensure!(
            status["instances"] == json!([])
                && status["spent_micro"].as_u64().is_some_and(|s| s > 0),
            "termination did not settle the reservation"
        );
        self.server.check_instances(&[])?;
        Ok(())
    }

    fn scene(&self) -> Result<()> {
        self.ok(&["session.reset", "--width", "256", "--height", "144"])?;
        // Same reference scene as tools/farm-smoke.sh. This script runs only
        // on the home, before a provider has ever received a ticket.
        let code = r#"
            const sc=C.scene;
            sc.render.engine="CYCLES"; sc.cycles.device="CPU";
            sc.cycles.use_denoising=false; sc.render.dither_intensity=0;
            const cam=D.objects.new("Cam",D.cameras.new("Cam"));
            sc.collection.objects.link(cam); cam.location=[4,-4,3];
            cam.rotation_euler=Vector([0,0,0]).sub(cam.location).to_track_quat("-Z","Y").to_euler();
            sc.camera=cam;
            await bpy.ops.mesh.primitive_cube_add({size:1.4});
            const l=D.objects.new("Key",D.lights.new("Key","POINT"));
            sc.collection.objects.link(l); l.data.energy=800; l.location=[3,-2,4];
            return true;
        "#;
        let code = if self.home.optix {
            code.replace("device=\"CPU\"", "device=\"GPU\"")
        } else {
            code.to_owned()
        };
        self.ok(&["script.run", "--json", &json!({"code":code}).to_string()])?;
        Ok(())
    }

    fn render(&self, pass: &str, number: usize, interrupt: bool) -> Result<Value> {
        let count = if self.home.optix { 1 } else { 2 };
        let dir = self.home.path().join(pass);
        let params = json!({"width":256,"height":144,"samples":if interrupt {16} else {8},
            "frame_start":1,"frame_end":FRAMES,"out_dir":dir});
        let mut cmd = self.command(&[
            "render.sequence",
            "--provider",
            "lab",
            "--preset",
            self.api.preset(),
            "--count",
            &count.to_string(),
            "--keep-warm",
            "30s",
            "--json",
            &params.to_string(),
        ]);
        let mut killed = false;
        let start = Instant::now();
        let output = run(&mut cmd, true, 300, || {
            self.server.counts()?;
            if interrupt && !killed {
                killed = self.server.interrupt_lease()?;
                ensure!(
                    killed || start.elapsed() < Duration::from_secs(90),
                    "no live lease to interrupt"
                );
            }
            Ok(())
        })
        .with_context(|| format!("{pass} render"))?;
        let elapsed = start.elapsed();
        ensure!(
            killed == interrupt && output["frames_rendered"] == FRAMES,
            "incomplete render"
        );
        for frame in 1..=FRAMES {
            let image = image::open(dir.join(format!("frame_{frame:04}.png")))?;
            ensure!(
                (image.width(), image.height()) == (256, 144),
                "wrong frame geometry"
            );
        }

        let root = self.home.path().join("r");
        until(15, "missing completed receipt", || {
            Ok(ba_supervisor::farm::snapshot(&root, true).is_some_and(|s| {
                s["jobs"]
                    .as_array()
                    .is_some_and(|jobs| jobs.len() >= number)
                    && s["jobs"][0]["stage"] == "complete"
            }))
        })?;
        let status = self.ok(&["status"])?;
        let job = &status["farm"]["jobs"][0];
        let home = job["home_frames"].as_u64().context("missing home count")?;
        let retries = job["retries"].as_u64().context("missing retry count")?;
        let hits = job["cache_hit_bytes"]
            .as_u64()
            .context("missing cache count")?;
        let sent = job["input_bytes_sent"]
            .as_u64()
            .context("missing input count")?;
        let lanes = job["lanes"].as_array().context("missing lane receipts")?;
        let mut remote = 0;
        for lane in lanes {
            let verified = lane["verified"].as_u64().context("missing lane count")?;
            ensure!(verified > 0, "idle contributor");
            remote += verified;
        }
        ensure!(
            home > 0
                && remote > 0
                && home + remote == FRAMES
                && job["verified"] == FRAMES
                && job["total"] == FRAMES,
            "not all frames verified exactly once"
        );
        ensure!(
            if interrupt {
                retries > 0
            } else {
                lanes.len() == count && retries == 0
            },
            "unexpected lane/retry counts"
        );
        ensure!(
            self.server.counts()?.creates == count,
            "warm pool was replaced"
        );
        eprintln!(
            "{pass}: {elapsed:?}, home={home}, remote={remote}, lanes={}, retries={retries}, \
            sent={sent} B, cache hits={hits} B",
            lanes.len()
        );
        Ok(job.clone())
    }
}

impl Drop for Trial {
    fn drop(&mut self) {
        // Keep the HTTP fixture alive for rollback, even if a check failed.
        let _ = self.server.publish();
        let _ = self.server.conflict(false);
        for args in [DOWN, &["--no-start", "session.shutdown"]] {
            let _ = run(&mut self.command(args), true, 15, || Ok(()));
        }
    }
}

/// Run explicitly with BAKU_CLOUD_OPTIX=1 and two GPU slots. Both processes
/// share this host's physical card, but retain independent state and identities.
#[test]
#[ignore = "opt-in Linux NVIDIA loopback GPU proof"]
fn optix_lane() -> Result<()> {
    if std::env::var("BAKU_CLOUD_OPTIX").as_deref() != Ok("1") {
        return Ok(());
    }
    let mut t = Trial::new(Api::Runpod)?;
    t.home.use_optix()?;
    t.server.use_optix()?;
    t.scene()?;
    for (n, pass) in ["optix-cold", "optix-warm"].iter().enumerate() {
        let receipt = t.render(pass, n + 1, false)?;
        ensure!(receipt["cycles"] == "OPTIX", "expected an OptiX receipt");
        if n == 1 {
            ensure!(
                receipt["cache_hit_bytes"].as_u64().is_some_and(|n| n > 0),
                "expected GPU cache hits"
            );
        }
    }
    t.ok(DOWN)?;
    t.wait_deleted(1)
}

#[test]
#[ignore = "real sandboxed Cycles, two loopback workers"]
fn linked_shots_share_cloud_store_leaves() -> Result<()> {
    let t = Trial::new(Api::Runpod)?;
    let root = t.home.path().join("studio");
    std::fs::create_dir_all(root.join("assets"))?;
    let master = root.join("assets/hero.blend");
    let code = r#"
        await ba.session.reset({});
        const c=D.collections.new('Hero'); C.scene.collection.children.link(c);
        const mesh=D.meshes.new('HeroMesh');
        mesh.from_pydata([[-.6,0,0],[.6,0,0],[0,0,1]],[],[[0,1,2]]);
        c.objects.link(D.objects.new('Hero',mesh));
        return await ba.session.save({path:params.path});
    "#;
    // The standalone core exporter flattens this fixture. Use the same
    // Blender session as the farm to preserve the linked Hero collection.
    t.ok(&[
        "--daemon",
        "script.run",
        "--json",
        &json!({"code":code,"params":{"path":master}}).to_string(),
    ])?;
    let bytes = std::fs::metadata(master)?.len();
    for n in 1..=2 {
        let dir = root.join(format!("shots/s{n}"));
        std::fs::create_dir_all(&dir)?;
        t.scene()?;
        let code = r#"
            await ba.session.save({path:params.path});
            D.libraries.load('//../../assets/hero.blend',{collections:['Hero'],link:true,override:true});
            C.scene.objects.get('Hero').location=[params.x,0,.5];
            return true;
        "#;
        t.ok(&[
            "script.run",
            "--json",
            &json!({"code":code,"params":{"path":dir.join("shot.blend"),"x":n}}).to_string(),
        ])?;
        let job = t.render(&format!("linked{n}"), n, false)?;
        if n == 2 {
            ensure!(
                job["cache_hit_bytes"].as_u64().unwrap() >= 2 * bytes,
                "both workers should reuse the complete master"
            );
        }
    }
    t.ok(DOWN)?;
    t.wait_deleted(2)
}

#[test]
#[ignore = "real sandboxed Cycles, two loopback workers"]
fn cold_warm_and_midlease_loss() -> Result<()> {
    let t = Trial::new(Api::Runpod)?;
    t.scene()?;
    let cold = t.render("cold", 1, false)?;
    ensure!(
        cold["input_bytes_sent"].as_u64().unwrap() > 0,
        "cold scene not transferred"
    );
    let status = t.status()?;
    let rows = status["instances"].as_array().unwrap();
    t.server.check_instances(rows)?;
    ensure!(
        rows.len() == 2 && rows[0]["invite"] != rows[1]["invite"],
        "expected two invitations"
    );

    // A new disposable identity cannot resume another worker's redeemed grant.
    let other = Node::new()?;
    let mut replay = other.command("ba");
    replay
        .args(["worker", "join", "--token", "--ephemeral"])
        .env("BAKU_JOIN_TOKEN", t.server.first_token()?);
    let rejection = run(&mut replay, false, 40, || Ok(()))?;
    ensure!(
        rejection["error"]["code"] == "CONNECTION_ERROR",
        "replay never reached worker"
    );

    // Even a live warm pool has no implicit permission on an ordinary request.
    let local = json!({"width":256,"height":144,"samples":2,"frame_start":1,
        "frame_end":6,"out_dir":t.home.path().join("local")});
    let local = t.ok(&["render.sequence", "--json", &local.to_string()])?;
    ensure!(local["frames_rendered"] == 6, "local render failed");
    let warm = t.render("warm", 2, false)?;
    ensure!(
        warm["cache_hit_bytes"].as_u64().unwrap() > 0,
        "no measured warm hits"
    );
    let status = t.ok(&["status"])?;
    let jobs = status["farm"]["jobs"]
        .as_array()
        .context("missing farm history")?;
    ensure!(
        jobs.len() == 2 && jobs[1]["total"] == FRAMES,
        "implicit run reached cloud pool"
    );
    for lane in cold["lanes"].as_array().unwrap() {
        ensure!(
            warm["lanes"]
                .as_array()
                .unwrap()
                .iter()
                .any(|l| l["id"] == lane["id"]),
            "warm run lost original worker"
        );
    }
    t.render("retry", 3, true)?;
    // A dead sibling must not hide the survivor or force a third POST.
    let survivor = t.up("30s", true)?;
    ensure!(
        survivor["created"] == 0
            && survivor["reused"] == 1
            && t.server.counts()?.creates == 2
            && rows.iter().any(|r| r["invite"] == survivor["invites"][0]),
        "surviving worker was not reused"
    );
    t.ok(DOWN)?;
    t.wait_deleted(2)
}

#[test]
#[ignore = "real ba workers and provider HTTP loopback"]
fn only_definitive_create_refusals_void_the_reservation() -> Result<()> {
    let t = Trial::new(Api::Runpod)?;
    for code in [400, 403, 404, 409, 422] {
        t.server.create_status(code)?;
        let reply = t.up("5m", false)?;
        assert!(
            reply["error"]["message"]
                .as_str()
                .unwrap()
                .contains(&format!("provider refused create (HTTP {code})"))
        );
        let status = t.status()?;
        assert_eq!(status["instances"], json!([]));
        assert_eq!(status["spent_micro"], 0);
    }
    let remove = ["farm", "provider", "rm", "lab"];
    t.ok(&remove)?;
    for code in [408, 500] {
        let t = Trial::new(Api::Runpod)?;
        t.server.create_status(code)?;
        t.up("5m", false)?;
        let status = t.status()?;
        let row = &status["instances"][0];
        assert_eq!(row["retiring"], true);
        assert!(row["reserved_micro"].as_u64().unwrap() > 0);
        t.invoke(&remove, false)?;
    }
    Ok(())
}

#[test]
#[ignore = "real ba workers and provider HTTP loopback"]
fn provider_contracts_and_lost_creates() -> Result<()> {
    for api in Api::ALL {
        eprintln!("testing {}", api.name());
        let t = Trial::new(api)?;
        let up = t.up("5m", true)?;
        ensure!(up["created"] == 1 && up["reused"] == 0, "cold up failed");
        let rows = t.status()?;
        let rows = rows["instances"].as_array().unwrap();
        t.server.check_instances(rows)?;
        ensure!(
            rows.len() == 1
                && rows[0]["preset"] == api.preset()
                && rows[0]["invite"] == up["invites"][0],
            "missing ledger binding"
        );
        let reuse = t.up("5m", true)?;
        ensure!(
            reuse["created"] == 0 && reuse["reused"] == 1 && reuse["invites"] == up["invites"],
            "up failed to reuse a ready lane"
        );
        if api == Api::Runpod {
            t.server.missing_detail(true)?;
            t.invoke(DOWN, false)?;
            ensure!(
                t.server.counts()?.deletes == 0 && t.status()?["instances"][0]["retiring"] == true,
                "a contradictory detail 404 released a listed live pod"
            );
            t.server.missing_detail(false)?;
            t.ok(RECONCILE)?;
        } else if api == Api::Shadeform {
            t.server.conflict(true)?;
            t.invoke(DOWN, false)?;
            ensure!(
                t.server.counts()?.conflicts > 0 && t.status()?["instances"][0]["retiring"] == true,
                "409 freed capacity"
            );
            t.server.conflict(false)?;
            t.ok(RECONCILE)?;
        } else if api == Api::Custom {
            t.server.delay_delete()?;
            t.invoke(DOWN, false)?;
            let counts = t.server.counts()?;
            ensure!(
                counts.accepted == 1
                    && counts.deletes == 0
                    && counts.lists >= 2
                    && t.status()?["instances"][0]["retiring"] == true,
                "a queued DELETE and detail 404 overrode a fresh live listing"
            );
            t.server.missing_detail(false)?;
            t.ok(RECONCILE)?;
        } else {
            t.ok(DOWN)?;
        }
        t.wait_deleted(1)?;
        // Deliberately no wait for the retiring broker. The next invite
        // must survive the final revoke / iroh shutdown race.

        // The vendor committed the POST, then lost the connection. Its first
        // listing is incomplete due to indexing delay. No second create is safe.
        t.server.lose_response()?;
        t.up("5m", false)?;
        let pending = t.status()?;
        let pending = &pending["instances"][0];
        ensure!(
            pending["id"].is_null()
                && pending["retiring"] == true
                && pending["reserved_micro"].as_u64().is_some_and(|n| n > 0),
            "lost-create liability forgotten"
        );
        t.up("5m", false)?;
        ensure!(
            t.server.counts()?.creates == 2,
            "ambiguous create was retried"
        );
        t.server.publish()?;
        t.ok(RECONCILE)?;
        t.wait_deleted(2)?;
        let counts = t.server.counts()?;
        ensure!(
            counts.quotes == 2
                && counts.creates == 2
                && counts.lists >= 3
                && counts.statuses >= 4
                && counts.deletes == 2
                && counts.confirmed == 2,
            "missing provider lifecycle calls: {counts:?}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "real local watcher and worker"]
fn budget_and_idle_reaping() -> Result<()> {
    let t = Trial::new(Api::Runpod)?;
    let args = [
        "farm",
        "up",
        "--provider",
        "lab",
        "--preset",
        "rtx5090",
        "--count",
        "2",
    ];
    let mut dry = args.to_vec();
    dry.push("--dry-run");
    let quote = t.ok(&dry)?;
    ensure!(
        quote["dry_run"] == true && quote["new"] == 2,
        "wrong dry run"
    );
    let mut over = args.to_vec();
    over.extend(["--max-usd", "0.01"]);
    let rejected = t.invoke(&over, false)?;
    ensure!(
        rejected["error"]["message"]
            .as_str()
            .is_some_and(|s| s.contains("--max-usd")),
        "expected an explicit budget rejection"
    );
    let mut impossible = args;
    *impossible.last_mut().unwrap() = "33";
    let rejected = t.invoke(&impossible, false)?;
    ensure!(
        rejected["error"]["message"]
            .as_str()
            .is_some_and(|s| s.contains("32 machines")),
        "exceeded broker capacity"
    );
    let mut excess = args;
    *excess.last_mut().unwrap() = "3";
    let rejected = t.invoke(&excess, false)?;
    ensure!(
        rejected["error"]["message"]
            .as_str()
            .is_some_and(|s| s.contains("instance limit")),
        "expected an instance cap refusal"
    );
    ensure!(
        t.server.counts()?.requests == 0 && t.status()?["instances"] == json!([]),
        "over-budget or dry request contacted provider"
    );
    ensure!(
        !t.home.path().join("c/baku/workers.json").exists(),
        "preflight started broker"
    );
    let up = t.up("6s", true)?;
    ensure!(up["created"] == 1, "idle test did not launch");
    let start = Instant::now();
    t.wait_deleted(1)?;
    ensure!(
        start.elapsed() >= Duration::from_secs(4),
        "worker returned before warm deadline"
    );
    Ok(())
}

#[test]
#[ignore = "kills a privately owned home broker"]
fn orphan_after_home_loss() -> Result<()> {
    let t = Trial::new(Api::Runpod)?;
    let mut broker = t.home.broker()?;
    t.up("5m", true)?;
    broker.kill()?;
    t.wait_deleted(1)?;

    // Keep one provider deletion blocked while the original home dies.
    // On restart its replacement knows no ephemeral grants. Reconcile
    // must finish the old liability without a second launch.
    let t = Trial::new(Api::Shadeform)?;
    let mut broker = t.home.broker()?;
    t.up("5m", true)?;
    t.server.conflict(true)?;
    broker.kill()?;
    until(25, "no orphan cleanup attempt", || {
        Ok(t.server.counts()?.conflicts > 0)
    })?;
    let _replacement = t.home.broker()?;
    t.server.conflict(false)?;
    t.ok(RECONCILE)?;
    t.wait_deleted(1)?;
    ensure!(
        t.server.counts()?.creates == 1,
        "restart duplicated the lease"
    );
    Ok(())
}

#[test]
#[ignore = "real ba CLI, daemon and provider HTTP loopback"]
fn ineligible_scene_fails_preflight_before_provider_create() -> Result<()> {
    let t = Trial::new(Api::Runpod)?;
    t.scene()?;
    let out_dir = t.home.path().join("preflight-out");
    let run_cloud = |extra_params: Value| -> Result<Value> {
        let mut params = json!({
            "width": 256,
            "height": 144,
            "samples": 4,
            "frame_start": 1,
            "frame_end": 4,

            "out_dir": out_dir,
        });
        if let Some(obj) = extra_params.as_object() {
            for (k, v) in obj {
                params[k] = v.clone();
            }
        }
        t.invoke(
            &[
                "render.sequence",
                "--provider",
                "lab",
                "--preset",
                t.api.preset(),
                "--count",
                "1",
                "--json",
                &params.to_string(),
            ],
            false,
        )
    };

    // 1. Denied `.ssh` credential asset -> refused before any provider call.
    let fake_ssh = t.home.path().join(".ssh");
    std::fs::create_dir_all(&fake_ssh)?;
    let fake_key = fake_ssh.join("id_ed25519");
    std::fs::write(&fake_key, b"PRIVATE KEY")?;
    t.ok(&[
        "script.run",
        "--json",
        &json!({
            "code": "const v = D.volumes.new('Secret'); v.filepath = params.path; v.use_fake_user = true; return true;",
            "params": {"path": fake_key}
        })
        .to_string(),
    ])?;
    let err = run_cloud(json!({}))?;
    let msg = err["error"]["message"].as_str().unwrap_or_default();
    ensure!(
        msg.contains("asset_outside_root") && msg.contains("id_ed25519"),
        "expected asset_outside_root with offending path, got: {err}"
    );
    ensure!(
        t.server.counts()?.creates == 0 && t.server.counts()?.requests == 0,
        "denied .ssh asset contacted cloud provider: {:?}",
        t.server.counts()?
    );

    // 2. Symlink pointing into `.ssh` -> refused before any provider call.
    #[cfg(unix)]
    {
        let link = t.home.path().join("innocent.vdb");
        std::os::unix::fs::symlink(&fake_key, &link)?;
        t.ok(&[
            "script.run",
            "--json",
            &json!({
                "code": "D.volumes.get('Secret').filepath = params.path; return true;",
                "params": {"path": link}
            })
            .to_string(),
        ])?;
        let err = run_cloud(json!({}))?;
        let msg = err["error"]["message"].as_str().unwrap_or_default();
        ensure!(
            msg.contains("asset_outside_root") && msg.contains("id_ed25519"),
            "expected symlink asset_outside_root, got: {err}"
        );
        ensure!(
            t.server.counts()?.creates == 0 && t.server.counts()?.requests == 0,
            "symlink to .ssh contacted cloud provider: {:?}",
            t.server.counts()?
        );
    }

    // 3. Missing external asset -> refused before any provider call.
    let missing = t.home.path().join("does-not-exist.vdb");
    t.ok(&[
        "script.run",
        "--json",
        &json!({
            "code": "D.volumes.get('Secret').filepath = params.path; return true;",
            "params": {"path": missing}
        })
        .to_string(),
    ])?;
    let err = run_cloud(json!({}))?;
    let msg = err["error"]["message"].as_str().unwrap_or_default();
    ensure!(
        msg.contains("missing_data"),
        "expected missing_data preflight refusal, got: {err}"
    );
    ensure!(
        t.server.counts()?.creates == 0 && t.server.counts()?.requests == 0,
        "missing asset contacted cloud provider: {:?}",
        t.server.counts()?
    );

    // 4. Explicit `--device CPU` on a GPU cloud preset -> refused before any provider call.
    t.scene()?;
    let err = run_cloud(json!({"device": "CPU"}))?;
    let msg = err["error"]["message"].as_str().unwrap_or_default();
    ensure!(
        msg.contains("cpu_only_device"),
        "expected cpu_only_device preflight refusal, got: {err}"
    );
    ensure!(
        t.server.counts()?.creates == 0 && t.server.counts()?.requests == 0,
        "CPU-only render contacted cloud provider: {:?}",
        t.server.counts()?
    );

    // 5. Non-Cycles engine (`BLENDER_EEVEE`) -> refused before any provider call.
    t.ok(&[
        "script.run",
        "--json",
        &json!({"code": "C.scene.render.engine = 'BLENDER_EEVEE'; return true;"}).to_string(),
    ])?;
    let err = run_cloud(json!({}))?;
    let msg = err["error"]["message"].as_str().unwrap_or_default();
    ensure!(
        msg.contains("not_cycles"),
        "expected not_cycles preflight refusal, got: {err}"
    );
    ensure!(
        t.server.counts()?.creates == 0 && t.server.counts()?.requests == 0,
        "non-Cycles scene contacted cloud provider: {:?}",
        t.server.counts()?
    );
    ensure!(
        t.status()?["instances"] == json!([]),
        "failed preflight must leave zero reservations"
    );
    Ok(())
}

#[test]
#[ignore = "real ba workers and provider HTTP loopback"]
fn ordered_preset_fallback_skips_stockout_and_exhaustion_fails_loudly() -> Result<()> {
    let t = Trial::new(Api::Runpod)?;
    let script_path = t.home.path().join("scene.blood");
    std::fs::write(
        &script_path,
        r#"use baku

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.08, 0.12, 0.18)?
    let mat = s.material("Mat", baku.pbr(0.8, 0.25, 0.2, 0.1, 0.4))?
    let b = s.box("Cube", 1.2, 1.2, 1.2)?.at(0.0, 0.0, 0.6)?.mat(mat)?
    b.key_loc(1, -0.4, 0.0, 0.6)?
    b.key_loc(2, 0.4, 0.0, 0.6)?
    let _ = s.light(baku.area(160.0, 1.5).at(-2.0, -2.5, 3.0).look_at(0.0, 0.0, 0.6))?.hide_from_camera()?
    s.shot(baku.Shot {
        frame: 1u32,
        name: "Cam",
        camera: baku.camera(42.0).at(0.0, -4.5, 1.8).look_at(0.0, 0.0, 0.6),
    })?
    s.lint()?
}
"#,
    )?;
    let build_out = t
        .command(&["run", script_path.to_str().unwrap(), "--no-qa"])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .output()?;
    ensure!(
        build_out.status.success(),
        "building fixture scene failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&build_out.stdout),
        String::from_utf8_lossy(&build_out.stderr)
    );

    // 1. Stockout rtx5090 -> --preset rtx5090,rtx4090,l40s falls through cleanly to rtx4090,
    //    emits preset_fallback warning on stderr, provisions rtx4090, and completes rendering!
    t.server.stockout_gpu(
        "NVIDIA GeForce RTX 5090",
        400,
        "There are no longer any instances available with the requested specifications",
    )?;
    let out_dir = t.home.path().join("fallback-frames");
    let output = t
        .command(&[
            "render.sequence",
            "--provider",
            "lab",
            "--preset",
            "rtx5090,rtx4090,l40s",
            "--count",
            "1",
            "--cloud-only",
            "--keep-warm",
            "60s",
            "--frame_start",
            "1",
            "--frame_end",
            "2",
            "--samples",
            "1",
            "--out_dir",
            out_dir.to_str().unwrap(),
        ])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .output()?;
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);
    ensure!(
        output.status.success(),
        "ordered preset fallback failed:\nstdout: {stdout}\nstderr: {stderr}"
    );
    ensure!(
        stderr.contains("preset_fallback")
            && stderr.contains("from=rtx5090")
            && stderr.contains("to=rtx4090"),
        "expected structured preset_fallback warning, got stderr: {stderr}"
    );
    let attempted = t.server.attempted_gpus()?;
    ensure!(
        attempted.first().map(String::as_str) == Some("NVIDIA GeForce RTX 5090")
            && attempted.iter().any(|g| g == "NVIDIA GeForce RTX 4090"),
        "expected rtx5090 then rtx4090 attempts, got: {attempted:?}"
    );
    ensure!(
        out_dir.join("frame_0001.png").is_file() && out_dir.join("frame_0002.png").is_file(),
        "fallback render did not write both frames"
    );
    t.ok(&["farm", "down", "--provider", "lab"])?;

    // 2. Single --preset rtx4090 continues to work unchanged.
    let single_dir = t.home.path().join("single-frames");
    let single = t.ok(&[
        "render.sequence",
        "--provider",
        "lab",
        "--preset",
        "rtx4090",
        "--count",
        "1",
        "--cloud-only",
        "--frame_start",
        "1",
        "--frame_end",
        "1",
        "--samples",
        "1",
        "--out_dir",
        single_dir.to_str().unwrap(),
    ])?;
    ensure!(
        single["frames_rendered"] == 1 && single_dir.join("frame_0001.png").is_file(),
        "single preset rtx4090 failed: {single}"
    );

    // 3. Stockout ALL 3 presets -> fails loudly naming every preset + exact errors,
    //    never silently falls back to local on --cloud-only!
    t.server.stockout_gpu(
        "NVIDIA GeForce RTX 4090",
        400,
        "out of stock in requested datacenter",
    )?;
    t.server.stockout_gpu(
        "NVIDIA L40S",
        503,
        "no available machines for L40S capacity",
    )?;
    let exhaust_dir = t.home.path().join("exhaust-frames");
    let exhaust = t
        .command(&[
            "render.sequence",
            "--provider",
            "lab",
            "--preset",
            "rtx5090,rtx4090,l40s",
            "--count",
            "1",
            "--cloud-only",
            "--frame_start",
            "1",
            "--frame_end",
            "1",
            "--samples",
            "1",
            "--out_dir",
            exhaust_dir.to_str().unwrap(),
        ])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .output()?;
    ensure!(
        !exhaust.status.success(),
        "exhausted presets must fail loudly"
    );
    let ex_all = format!(
        "{}\n{}",
        String::from_utf8_lossy(&exhaust.stdout),
        String::from_utf8_lossy(&exhaust.stderr)
    );
    ensure!(
        ex_all.contains("rtx5090") && ex_all.contains("rtx4090") && ex_all.contains("l40s"),
        "exhausted preset error must name all 3 attempted presets: {ex_all}"
    );
    ensure!(
        !exhaust_dir.join("frame_0001.png").exists(),
        "--cloud-only must never silently fall back to local on preset exhaustion"
    );

    // 4. One-shot & two-step `ba run --cloud-only --preset rtx5090,rtx4090,l40s` with rtx5090 stocked out.
    t.server.stockout_gpu(
        "NVIDIA GeForce RTX 4090",
        200,
        "",
    )?;
    // Re-enable rtx4090 (keep rtx5090 stocked out) by using a fresh Trial for two-step + one-shot ba run.
    let t2 = Trial::new(Api::Runpod)?;
    std::fs::create_dir_all(t2.home.path().join("studio"))?;
    t2.server.stockout_gpu(
        "NVIDIA GeForce RTX 5090",
        400,
        "There are no longer any instances available with the requested specifications",
    )?;
    let studio_dir = t2.home.path().join("studio");
    let run_script = studio_dir.join("cloud_run.blood");
    std::fs::write(
        &run_script,
        r#"use baku

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.08, 0.12, 0.18)?
    let mat = s.material("Mat", baku.pbr(0.8, 0.25, 0.2, 0.1, 0.4))?
    let _ = s.box("Cube", 1.2, 1.2, 1.2)?.at(0.0, 0.0, 0.6)?.mat(mat)?
    let _ = s.light(baku.area(160.0, 1.5).at(-2.0, -2.5, 3.0).look_at(0.0, 0.0, 0.6))?.hide_from_camera()?
    s.shot(baku.Shot {
        frame: 1u32,
        name: "Cam",
        camera: baku.camera(42.0).at(0.0, -4.5, 1.8).look_at(0.0, 0.0, 0.6),
    })?
    s.lint()?
}
"#,
    )?;
    let oneshot_dir = studio_dir.join("oneshot-frames");
    let oneshot = t2
        .command(&[
            "run",
            run_script.to_str().unwrap(),
            "--provider",
            "lab",
            "--preset",
            "rtx5090,rtx4090",
            "--count",
            "1",
            "--cloud-only",
            "--keep-warm",
            "60s",
            "--frame_start",
            "1",
            "--frame_end",
            "1",
            "--samples",
            "1",
            "--out_dir",
            oneshot_dir.to_str().unwrap(),
        ])
        .current_dir(&studio_dir)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .output()?;
    ensure!(
        oneshot.status.success() && oneshot_dir.join("frame_0001.png").is_file(),
        "one-shot ba run --cloud-only --preset rtx5090,rtx4090 failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&oneshot.stdout),
        String::from_utf8_lossy(&oneshot.stderr)
    );
    // Step 2: render.sequence on the pinned two-step session without repeating --preset!
    let step2_dir = t2.home.path().join("step2-frames");
    let step2 = t2
        .command(&[
            "render.sequence",
            "--provider",
            "lab",
            "--count",
            "1",
            "--cloud-only",
            "--frame_start",
            "1",
            "--frame_end",
            "1",
            "--samples",
            "1",
            "--out_dir",
            step2_dir.to_str().unwrap(),
        ])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .output()?;
    ensure!(
        step2.status.success() && step2_dir.join("frame_0001.png").is_file(),
        "two-step render.sequence reusing pinned fallback preset failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&step2.stdout),
        String::from_utf8_lossy(&step2.stderr)
    );
    t2.ok(&["farm", "down", "--provider", "lab"])?;

    // 5. Reject --chunk_size explicitly so agents/users cannot sabotage adaptive chunking.
    let bad_chunk = t
        .command(&[
            "render.sequence",
            "--frame_start",
            "1",
            "--frame_end",
            "2",
            "--chunk_size",
            "1",
            "--out_dir",
            exhaust_dir.to_str().unwrap(),
        ])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .output()?;
    ensure!(
        !bad_chunk.status.success(),
        "--chunk_size must be rejected as removed public knob"
    );

    t.ok(&["farm", "down", "--provider", "lab"])?;
    Ok(())
}

/// Opt-in standalone loopback API for an external, isolated cold-start trial.
/// `BAKU_CLOUD_SERVE=runpod ... --ignored --exact foreground_provider --nocapture`
/// Use IMAGE, --namespace isolated and the default 3600 s lifetime. An optional
/// BAKU_CLOUD_STOP file lets the caller end the trial and reap workers early.
#[test]
#[ignore = "set BAKU_CLOUD_SERVE to a provider name to opt in"]
fn foreground_provider() -> Result<()> {
    let Ok(name) = env::var("BAKU_CLOUD_SERVE") else {
        return Ok(());
    };
    let api = Api::ALL
        .into_iter()
        .find(|a| a.name() == name)
        .context("unknown provider")?;
    let port = env::var("BAKU_CLOUD_PORT")
        .unwrap_or_else(|_| "0".into())
        .parse()?;
    let seconds = env::var("BAKU_CLOUD_SECONDS")
        .unwrap_or_else(|_| "600".into())
        .parse::<u64>()?;
    ensure!(
        (1..=1800).contains(&seconds),
        "server duration must be 1..1800 s"
    );
    let stop = env::var_os("BAKU_CLOUD_STOP").map(PathBuf::from);
    let server = Server::start(api, port)?;
    eprintln!("BAKU_FARM_MOCK_HTTP={}", server.addr);
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(seconds)
        && !stop.as_deref().is_some_and(Path::exists)
    {
        server.counts()?;
        thread::sleep(Duration::from_millis(100));
    }
    eprintln!("{}: {:?}", api.name(), server.counts()?);
    Ok(())
}
