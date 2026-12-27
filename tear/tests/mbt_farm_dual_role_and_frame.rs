//! P-DR-1..2 & P-RF-1..2: Tear coverage for dual-role Home+Worker installations
//! (concurrent outbound + inbound jobs sharing `gpu_slot` and foreground demand
//! with zero role conflict) and `render.frame --worker` / `--farm` remote
//! single-still dispatch (PNG, OPEN_EXR, auto-select, and unknown-worker errors).

use anyhow::{Context, Result, bail, ensure};
use ba_commands::{
    CommandContext, NativeEngine, SessionState, handlers::render::handle_frame, render_plan,
};
use ba_daemon::farm::{
    is_other_role_active, redact_ticket_error, resolve_role_endpoints,
};
use ba_farm::{
    CancellationToken, Device, Product, Recipe, Unit,
    broker::{Cohort, Event, Home},
    endpoint::Network,
    trust::{Role, Trust},
    wire::Reason,
    worker::{Renderer, Worker},
};
use ba_imaging::{ExrCodec, ExrDepth, ExrWindow, encode_exr_beauty};
use ba_protocol::{
    BaConfig, CommandError, ErrorCode,
    farm::{FarmClient, Outcome, RenderLane, Roster, RunSpec, Worker as RosterWorker},
    platform::OwnerOnly,
};
use ba_supervisor::{farm, gpu_slot};
use std::{
    fs,
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};
use tear_pbt::prelude::*;

const COHORT: Cohort = Cohort {
    abi: [21; 32],
    profile: [22; 32],
    device: Device::Cpu,
};

fn solid_png(w: u32, h: u32, rgba: [u8; 4]) -> Vec<u8> {
    let mut pixels = Vec::with_capacity((w * h * 4) as usize);
    for _ in 0..(w * h) {
        pixels.extend_from_slice(&rgba);
    }
    ba_imaging::encode_png_rgba8(w, h, &pixels, ba_imaging::PngChannels::Rgba).unwrap()
}

fn lock_broker(path: &Path) -> Result<fs::File> {
    let file = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .owner_only()
        .open(path)?;
    file.try_lock().context("broker lock already held")?;
    Ok(file)
}

/// Worker renderer that enforces the host's shared `gpu_slot` admission on
/// every inbound frame and records peak concurrent slot occupancy.
struct SlotGuardedRenderer {
    cfg: BaConfig,
    payload: Vec<u8>,
    calls: Arc<AtomicUsize>,
    in_flight: Arc<AtomicUsize>,
    peak: Arc<AtomicUsize>,
}

impl Renderer for SlotGuardedRenderer {
    fn busy(&self) -> bool {
        // Match ba-daemon's Launcher::busy: while this worker holds its own
        // slot, only higher-priority local pressure yields it.
        if self.in_flight.load(Ordering::SeqCst) > 0 {
            gpu_slot::farm_pressure(&self.cfg, true)
        } else {
            gpu_slot::farm_busy(&self.cfg, true)
        }
    }

    async fn render(
        &self,
        _: Arc<tempfile::TempPath>,
        _: Recipe,
        _: Unit,
        _: CancellationToken,
    ) -> std::result::Result<Vec<u8>, Reason> {
        let Some(_slot) = gpu_slot::farm_try_acquire(&self.cfg, true, std::process::id())
            .map_err(|_| Reason::Failed)?
        else {
            return Err(Reason::LocalPriority);
        };
        let cur = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak.fetch_max(cur, Ordering::SeqCst);
        tokio::time::sleep(Duration::from_millis(5)).await;
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
        Ok(self.payload.clone())
    }
}

struct SwitchableRenderer {
    payload: Arc<Mutex<Vec<u8>>>,
    calls: Arc<AtomicUsize>,
}

impl Renderer for SwitchableRenderer {
    fn busy(&self) -> bool {
        false
    }

    async fn render(
        &self,
        _: Arc<tempfile::TempPath>,
        _: Recipe,
        _: Unit,
        _: CancellationToken,
    ) -> std::result::Result<Vec<u8>, Reason> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(self.payload.lock().unwrap().clone())
    }
}

async fn drain_pinned_run(
    home: &Home,
    generation: ba_farm::Id,
    worker_id: String,
    session: &str,
    frames: Vec<i32>,
    expected_png: &[u8],
) -> Result<usize> {
    let spec = RunSpec {
        worker: Some(worker_id),
        calibration: Default::default(),
        session: session.into(),
        job: None,
        frames: frames.clone(),
        chunk_size: 1,
        recipe: Recipe {
            device: Device::Cpu,
            product: Product::Sequence,
            width: 16,
            height: 16,
            percentage: 100,
            samples: 4,
        },
        extensions: Default::default(),
    };
    let mut run = home
        .start(spec, generation, b"BLENDER dual-role scene")?
        .context("pinned run failed to start")?;
    let mut seen = Vec::new();
    loop {
        match run.next().await? {
            Event::Render { unit, .. } => {
                bail!("pinned run rendered frame {} locally on home", unit.frame)
            }
            Event::Verified { unit, png, .. } => {
                ensure!(png == expected_png, "frame {} payload mismatch", unit.frame);
                seen.push(unit.frame);
            }
            Event::Complete => break,
        }
    }
    seen.sort_unstable();
    ensure!(seen == frames, "expected frames {frames:?}, got {seen:?}");
    Ok(seen.len())
}

/// P-DR-1: Host A runs BOTH Home (outbound job -> Host C) and Worker (inbound
/// job <- Host B) concurrently on one config/runtime/state root, sharing
/// `gpu_slot` admission and the `foreground` demand file with zero role conflict.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn p_dr_1_dual_role_concurrent_outbound_and_inbound_shares_gpu_slot() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let net = Network {
        loopback: true,
        ..Default::default()
    };

    // Host A: single installation root shared by its Home and Worker roles.
    let cfg_a_dir = dir.path().join("host_a/baku");
    let rt_a = dir.path().join("host_a/rt");
    let state_a = dir.path().join("host_a/state");
    fs::create_dir_all(&state_a)?;
    let priv_a = farm::prepare_endpoints(&rt_a)?;
    let slot_prefix_a = rt_a.join("gpu-slot");
    let cfg_a = BaConfig {
        farm: true,
        gpu_slots: 1,
        gpu_slot_prefix: Some(slot_prefix_a.clone()),
        ..BaConfig::default()
    };

    // Primary role on Host A: Home.
    let home_a_ep = resolve_role_endpoints(&rt_a, &priv_a, &cfg_a_dir, Role::Home)?;
    ensure!(home_a_ep.primary && home_a_ep.trust == cfg_a_dir);
    ensure!(home_a_ep.admin == farm::admin_path(&rt_a));
    let _home_a_lock = lock_broker(&home_a_ep.lock)?;
    let home_a = Home::new(
        Trust::open(&home_a_ep.trust, Role::Home)?,
        state_a.join("runs"),
        vec![COHORT],
    )?;
    let server_a = home_a.listen(net).await?;

    // Secondary role on Host A: Worker (same config/runtime/state/gpu_slot).
    let worker_a_ep = resolve_role_endpoints(&rt_a, &priv_a, &cfg_a_dir, Role::Worker)?;
    ensure!(!worker_a_ep.primary && worker_a_ep.trust == cfg_a_dir.join("worker"));
    ensure!(worker_a_ep.admin == farm::role_admin_path(&rt_a, "worker"));
    ensure!(worker_a_ep.lock != home_a_ep.lock);
    let _worker_a_lock = lock_broker(&worker_a_ep.lock)?;
    let worker_a_trust = Trust::open(&worker_a_ep.trust, Role::Worker)?;
    ensure!(worker_a_trust.id() != home_a.id());
    ensure!(is_other_role_active(&rt_a, &cfg_a_dir, Role::Worker));
    ensure!(is_other_role_active(&rt_a, &cfg_a_dir, Role::Home));

    // Shared gpu_slot admission: a local render on Host A blocks inbound farm
    // acquisition on the exact same slot prefix; releasing it frees the slot.
    let local_slot = gpu_slot::try_acquire(&slot_prefix_a, 1)?.context("local slot")?;
    ensure!(gpu_slot::farm_busy(&cfg_a, true));
    ensure!(
        gpu_slot::farm_try_acquire(&cfg_a, true, 51_001)
            .map_err(anyhow::Error::msg)?
            .is_none(),
        "inbound worker must not acquire a slot held by a local render"
    );
    drop(local_slot);
    ensure!(!gpu_slot::farm_busy(&cfg_a, true));
    let held_farm = gpu_slot::farm_try_acquire(&cfg_a, true, 51_002)
        .map_err(anyhow::Error::msg)?
        .context("farm slot free after local release")?;
    ensure!(
        gpu_slot::farm_try_acquire(&cfg_a, true, 51_003)
            .map_err(anyhow::Error::msg)?
            .is_none(),
        "second farm child must not oversubscribe gpu_slots=1"
    );
    drop(held_farm);

    // Shared foreground demand file on Host A's runtime root.
    let local_demand = farm::demand_file(&rt_a)?;
    let worker_demand = farm::demand_file(&rt_a)?;
    local_demand.lock_shared()?;
    ensure!(farm::local_priority(&worker_demand));
    drop(local_demand);
    ensure!(!farm::local_priority(&worker_demand));

    let png_a = solid_png(16, 16, [30, 140, 220, 255]);
    let png_c = solid_png(16, 16, [220, 90, 40, 255]);
    let calls_a = Arc::new(AtomicUsize::new(0));
    let in_flight_a = Arc::new(AtomicUsize::new(0));
    let peak_a = Arc::new(AtomicUsize::new(0));
    let calls_c = Arc::new(AtomicUsize::new(0));

    let worker_a = Arc::new(
        Worker::bind(
            worker_a_trust,
            net,
            state_a.join("cache"),
            COHORT,
            SlotGuardedRenderer {
                cfg: cfg_a.clone(),
                payload: png_a.clone(),
                calls: calls_a.clone(),
                in_flight: in_flight_a,
                peak: peak_a.clone(),
            },
        )
        .await?
        .with_hostname("host-a".into()),
    );

    // Host C: worker paired to Host A's Home (serves Host A's outbound job).
    let worker_c = Arc::new(
        Worker::bind(
            Trust::open(&dir.path().join("host_c/baku"), Role::Worker)?,
            net,
            dir.path().join("host_c/cache"),
            COHORT,
            SwitchableRenderer {
                payload: Arc::new(Mutex::new(png_c.clone())),
                calls: calls_c.clone(),
            },
        )
        .await?
        .with_hostname("host-c".into()),
    );
    let gen_a = [0xA1; 16];
    let ticket_c = home_a
        .host(worker_c.id(), gen_a, server_a.address()?)?
        .context("ticket for host C")?;
    let sess_c = worker_c.connect(Some(&ticket_c.encode())).await?;
    let wc = worker_c.clone();
    let task_c = tokio::spawn(async move { wc.serve(sess_c).await });

    // Host B: separate Home that pairs Host A's Worker (drives Host A's inbound job).
    let home_b = Home::new(
        Trust::open(&dir.path().join("host_b/baku"), Role::Home)?,
        dir.path().join("host_b/runs"),
        vec![COHORT],
    )?;
    let server_b = home_b.listen(net).await?;
    let gen_b = [0xB2; 16];
    let ticket_a = home_b
        .host(worker_a.id(), gen_b, server_b.address()?)?
        .context("ticket for host A worker")?;
    let sess_a = worker_a.connect(Some(&ticket_a.encode())).await?;
    let wa = worker_a.clone();
    let task_a = tokio::spawn(async move { wa.serve(sess_a).await });

    tokio::time::timeout(Duration::from_secs(20), async {
        while !home_a.ready(gen_a, Device::Cpu) || !home_b.ready(gen_b, Device::Cpu) {
            tokio::task::yield_now().await;
        }
        let (out_count, in_count) = tokio::try_join!(
            drain_pinned_run(
                &home_a,
                gen_a,
                worker_c.id().to_string(),
                "outbound-a",
                vec![1, 2, 3, 4],
                &png_c,
            ),
            drain_pinned_run(
                &home_b,
                gen_b,
                worker_a.id().to_string(),
                "inbound-b",
                vec![10, 11, 12, 13],
                &png_a,
            ),
        )?;
        ensure!(out_count == 4 && in_count == 4);
        Ok::<_, anyhow::Error>(())
    })
    .await??;

    ensure!(calls_a.load(Ordering::SeqCst) == 4);
    ensure!(calls_c.load(Ordering::SeqCst) == 4);
    ensure!(
        peak_a.load(Ordering::SeqCst) == 1,
        "shared gpu_slot must cap concurrent inbound renders at 1 (got {})",
        peak_a.load(Ordering::SeqCst)
    );
    ensure!(home_a.active() && home_b.active());

    // Revoking Host B from Host A's Worker must leave Host A's Home active.
    ensure!(worker_a.revoke(&home_b.id().to_string())?);
    ensure!(home_a.active());
    ensure!(is_other_role_active(&rt_a, &cfg_a_dir, Role::Worker));

    task_a.abort();
    task_c.abort();
    let _ = (task_a.await, task_c.await);
    worker_a.shutdown().await?;
    worker_c.shutdown().await?;
    server_b.shutdown().await?;
    server_a.shutdown().await?;
    Ok(())
}

/// P-DR-2: Regardless of which role initializes first (Home-first or
/// Worker-first) and across repeated reopens, both roles keep disjoint trust
/// stores, identities, locks and admin sockets, and ticket redaction never
/// leaks bearer material.
#[tear_pbt::test(profile = "pr")]
fn p_dr_2_role_ordering_disjointness_and_ticket_redaction() {
    let cases = r#gen::tuple((r#gen::bool(), r#gen::bytes_len(13)));
    property(cases, |cx, (home_first, raw_secret)| {
        let reopens = raw_secret[0];
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("baku");
        let rt = dir.path().join("rt");
        let private = farm::prepare_endpoints(&rt).unwrap();
        let (first, second) = if home_first {
            cx.collect("home-first");
            (Role::Home, Role::Worker)
        } else {
            cx.collect("worker-first");
            (Role::Worker, Role::Home)
        };

        let ep1 = resolve_role_endpoints(&rt, &private, &base, first).unwrap();
        assert!(ep1.primary);
        assert_eq!(ep1.trust, base);
        assert_eq!(ep1.admin, farm::admin_path(&rt));
        let t1 = Trust::open(&ep1.trust, first).unwrap();
        let id1 = t1.id();

        let ep2 = resolve_role_endpoints(&rt, &private, &base, second).unwrap();
        assert!(!ep2.primary);
        assert_eq!(ep2.trust, base.join(second.as_str()));
        assert_eq!(ep2.admin, farm::role_admin_path(&rt, second.as_str()));
        assert_ne!(ep1.lock, ep2.lock);
        assert_ne!(ep1.admin, ep2.admin);
        let t2 = Trust::open(&ep2.trust, second).unwrap();
        let id2 = t2.id();
        assert_ne!(id1, id2);
        drop((t1, t2));

        for _ in 0..=(reopens % 3) {
            let r2 = resolve_role_endpoints(&rt, &private, &base, second).unwrap();
            let r1 = resolve_role_endpoints(&rt, &private, &base, first).unwrap();
            assert_eq!(r1.trust, ep1.trust);
            assert_eq!(r2.trust, ep2.trust);
            assert_eq!(r1.admin, ep1.admin);
            assert_eq!(r2.admin, ep2.admin);
            assert_eq!(Trust::open(&r1.trust, first).unwrap().id(), id1);
            assert_eq!(Trust::open(&r2.trust, second).unwrap().id(), id2);
        }

        let hex_secret: String = raw_secret[1..].iter().map(|b| format!("{b:02x}")).collect();
        let ticket = format!("bakuwrk1_{hex_secret}");
        let err = anyhow::anyhow!("pairing rejected for {ticket}: invitation expired");
        let redacted = redact_ticket_error(&err, &ticket);
        assert!(!redacted.contains(&ticket));
        assert!(redacted.contains("invitation expired"));
    })
    .seed(0x5044_5232_0001)
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-DR-2")
    .title("dual-role trust stores, locks, sockets and identities stay disjoint across role order and reopens")
    .check();
}

struct LoopbackClient {
    rt: tokio::runtime::Handle,
    home: Home,
    generation: ba_farm::Id,
}

impl FarmClient for LoopbackClient {
    fn roster(&self) -> std::result::Result<Roster, &'static str> {
        Ok(self.home.roster(self.generation))
    }

    fn available(&self, _session: &str) -> bool {
        self.home.ready(self.generation, Device::Cpu)
    }

    fn local_only(&self, _session: &str, _reason: &'static str) {}

    fn run(
        &self,
        spec: &RunSpec,
        scene: &[u8],
        lane: &mut dyn RenderLane,
    ) -> std::result::Result<Outcome, CommandError> {
        let mut run = match self
            .home
            .start(spec.clone(), self.generation, scene.to_vec())
        {
            Ok(Some(run)) => run,
            Ok(None) => return Ok(Outcome::Local("worker_unavailable")),
            Err(e) => {
                return Err(CommandError::new(
                    ErrorCode::InvalidState,
                    format!("{e:#}"),
                ));
            }
        };
        self.rt.block_on(async {
            loop {
                match run.next().await {
                    Ok(Event::Render { .. }) => {
                        return Err(CommandError::new(
                            ErrorCode::InvalidState,
                            "unexpected local render for remote render.frame",
                        ));
                    }
                    Ok(Event::Verified {
                        unit,
                        png,
                        elapsed_ms,
                        ..
                    }) => lane.verified(unit, &png, elapsed_ms)?,
                    Ok(Event::Complete) => return Ok(Outcome::Complete),
                    Err(e) => {
                        return Err(CommandError::new(
                            ErrorCode::InvalidState,
                            format!("{e:#}"),
                        ));
                    }
                }
            }
        })
    }
}

struct ResetFarmClient;
impl Drop for ResetFarmClient {
    fn drop(&mut self) {
        render_plan::install(None);
    }
}

/// P-RF-1: `render.frame` dispatches single stills (PNG and OPEN_EXR) to a
/// paired loopback worker by hostname, 8-hex ID prefix, or `--farm`
/// auto-selection, restores scene overrides, and rejects unknown workers and
/// unsupported preset/format combinations without writing output files.
#[test]
fn p_rf_1_render_frame_remote_dispatch_png_exr_and_unknown_worker() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(3)
        .enable_all()
        .build()?;
    let net = Network {
        loopback: true,
        ..Default::default()
    };
    let expected_png = solid_png(16, 16, [19, 180, 110, 255]);
    let payload = Arc::new(Mutex::new(expected_png.clone()));
    let calls = Arc::new(AtomicUsize::new(0));
    let generation = [0xC3; 16];

    let (home, server, worker, serve_task) = rt.block_on(async {
        let home = Home::new(
            Trust::open(&dir.path().join("home"), Role::Home)?,
            dir.path().join("runs"),
            vec![COHORT],
        )?;
        let server = home.listen(net).await?;
        let worker = Arc::new(
            Worker::bind(
                Trust::open(&dir.path().join("worker"), Role::Worker)?,
                net,
                dir.path().join("cache"),
                COHORT,
                SwitchableRenderer {
                    payload: payload.clone(),
                    calls: calls.clone(),
                },
            )
            .await?
            .with_hostname("studio-gpu".into()),
        );
        let ticket = home
            .host(worker.id(), generation, server.address()?)?
            .context("invite")?;
        let session = worker.connect(Some(&ticket.encode())).await?;
        let peer = worker.clone();
        let task = tokio::spawn(async move { peer.serve(session).await });
        tokio::time::timeout(Duration::from_secs(15), async {
            while !home.ready(generation, Device::Cpu) {
                tokio::task::yield_now().await;
            }
        })
        .await?;
        Ok::<_, anyhow::Error>((home, server, worker, task))
    })?;
    let worker_id = worker.id().to_string();

    render_plan::install(Some(Box::new(LoopbackClient {
        rt: rt.handle().clone(),
        home: home.clone(),
        generation,
    })));
    let _reset = ResetFarmClient;

    let mut eng = NativeEngine::new()?;
    eng.rna_set_str("scene.render.engine", "CYCLES")?;
    eng.rna_set_str("scene.render.image_settings.color_mode", "RGBA")?;
    let orig_w = eng.rna_get_json("scene.render.resolution_x")?;
    let orig_h = eng.rna_get_json("scene.render.resolution_y")?;
    let mut state = SessionState::new("tear-still");
    let mut cfg = BaConfig {
        farm: true,
        ..Default::default()
    };
    let specs = ba_spec::SpecRegistry::load_all();
    let mut ctx = CommandContext {
        engine: &mut eng,
        state: &mut state,
        config: &mut cfg,
        registry: &specs,
        registered_commands: &[],
    };

    // 1. Unknown worker names and unknown hex prefixes fail cleanly and list available workers.
    for bad in ["no-such-worker", "deadbeef"] {
        let bad_out = dir.path().join(format!("bad-{bad}.png"));
        let err = handle_frame(
            &mut ctx,
            &serde_json::json!({
                "frame": 1,
                "path": bad_out,
                "width": 16,
                "height": 16,
                "samples": 4,
                "engine": "CYCLES",
                "device": "CPU",
                "worker": bad,
                "attach": "none",
                "view": {"location": [0, -5, 2], "target": [0, 0, 0]},
            }),
        )
        .expect_err("unknown worker must fail");
        ensure!(err.message.contains("Available workers:"), "{}", err.message);
        ensure!(err.message.contains(&worker_id), "{}", err.message);
        ensure!(!err.message.contains(bad), "must not echo selector: {}", err.message);
        ensure!(!bad_out.exists());
    }
    ensure!(calls.load(Ordering::SeqCst) == 0);

    // 2. Unsupported preset and format combinations fail fast without writing output.
    let bad_preset = dir.path().join("bad-preset.png");
    let err = handle_frame(
        &mut ctx,
        &serde_json::json!({
            "preset": "workbench",
            "path": bad_preset,
            "worker": "studio-gpu",
            "attach": "none",
        }),
    )
    .expect_err("workbench preset must be rejected for farm");
    ensure!(err.code == ErrorCode::ValidationError);
    ensure!(!bad_preset.exists());

    let bad_jpeg = dir.path().join("bad.jpg");
    let err = handle_frame(
        &mut ctx,
        &serde_json::json!({
            "file_format": "JPEG",
            "path": bad_jpeg,
            "worker": "studio-gpu",
            "attach": "none",
        }),
    )
    .expect_err("JPEG must be rejected for farm");
    ensure!(err.code == ErrorCode::ValidationError);
    ensure!(!bad_jpeg.exists());

    // 3. Pinned by hostname (PNG).
    let out_host = dir.path().join("by-host.png");
    let res = handle_frame(
        &mut ctx,
        &serde_json::json!({
            "frame": 11,
            "path": out_host,
            "width": 16,
            "height": 16,
            "samples": 4,
            "engine": "CYCLES",
            "device": "CPU",
            "worker": "studio-gpu",
            "attach": "none",
            "view": {"location": [0, -5, 2], "target": [0, 0, 0]},
        }),
    )
    .expect("render.frame by hostname");
    ensure!(res["frame"] == 11 && res["width"] == 16 && res["height"] == 16);
    ensure!(res["first_render_in_session"] == false);
    ensure!(fs::read(&out_host)? == expected_png);
    ensure!(calls.load(Ordering::SeqCst) == 1);

    // 4. Pinned by 8-hex ID prefix (PNG).
    let out_prefix = dir.path().join("by-prefix.png");
    let res = handle_frame(
        &mut ctx,
        &serde_json::json!({
            "frame": 12,
            "path": out_prefix,
            "width": 16,
            "height": 16,
            "samples": 4,
            "engine": "CYCLES",
            "device": "CPU",
            "worker": &worker_id[..8],
            "attach": "none",
            "view": {"location": [0, -5, 2], "target": [0, 0, 0]},
        }),
    )
    .expect("render.frame by 8-hex prefix");
    ensure!(res["frame"] == 12);
    ensure!(fs::read(&out_prefix)? == expected_png);
    ensure!(calls.load(Ordering::SeqCst) == 2);

    // 5. Auto-selected via --farm (PNG).
    let out_auto = dir.path().join("auto.png");
    let res = handle_frame(
        &mut ctx,
        &serde_json::json!({
            "frame": 13,
            "path": out_auto,
            "width": 16,
            "height": 16,
            "samples": 4,
            "engine": "CYCLES",
            "device": "CPU",
            "farm": true,
            "attach": "none",
            "view": {"location": [0, -5, 2], "target": [0, 0, 0]},
        }),
    )
    .expect("render.frame --farm");
    ensure!(res["frame"] == 13);
    ensure!(fs::read(&out_auto)? == expected_png);
    ensure!(calls.load(Ordering::SeqCst) == 3);

    // 6. Pinned OPEN_EXR still over the paired loopback worker.
    let linear = vec![[0.25f32, 0.5, 0.75, 1.0]; 16 * 16];
    let expected_exr = encode_exr_beauty(
        &linear,
        ExrDepth::Float,
        ExrCodec::Zip,
        ExrWindow::full(16, 16),
    )
    .map_err(anyhow::Error::msg)?;
    *payload.lock().unwrap() = expected_exr.clone();
    let out_exr = dir.path().join("still.exr");
    let res = handle_frame(
        &mut ctx,
        &serde_json::json!({
            "frame": 14,
            "path": out_exr,
            "file_format": "OPEN_EXR",
            "width": 16,
            "height": 16,
            "samples": 4,
            "engine": "CYCLES",
            "device": "CPU",
            "worker": "studio-gpu",
            "attach": "none",
            "view": {"location": [0, -5, 2], "target": [0, 0, 0]},
        }),
    )
    .expect("render.frame OPEN_EXR --worker");
    ensure!(res["frame"] == 14 && res["file_format"] == "OPEN_EXR");
    ensure!(res["sha256"].as_str().is_some_and(|s| s.len() == 64));
    ensure!(fs::read(&out_exr)? == expected_exr);
    ensure!(calls.load(Ordering::SeqCst) == 4);

    // 7. Scene overrides were restored after every remote render.frame call.
    ensure!(ctx.engine.rna_get_json("scene.render.resolution_x")? == orig_w);
    ensure!(ctx.engine.rna_get_json("scene.render.resolution_y")? == orig_h);

    rt.block_on(async {
        serve_task.abort();
        let _ = serve_task.await;
        worker.shutdown().await?;
        server.shutdown().await?;
        Ok::<_, anyhow::Error>(())
    })?;
    Ok(())
}

/// P-RF-2: Arbitrary unknown worker selectors are always rejected with
/// `available_workers` containing `home` and every paired worker ID, without
/// echoing the caller-supplied selector.
#[tear_pbt::test(profile = "pr")]
fn p_rf_2_unknown_worker_selectors_list_available_without_echoing() {
    let spec = ba_spec::SpecRegistry::find_command("render.frame").unwrap();
    for key in [
        "worker",
        "farm",
        "farm_calibration",
        "ext_sources",
        "require_extensions",
        "bake_actors",
    ] {
        assert!(
            spec.params_schema["properties"].get(key).is_some(),
            "render.frame missing param {key}"
        );
    }
    let worker_id = "ab".repeat(32);
    let roster = Roster {
        workers: vec![RosterWorker {
            id: worker_id.clone(),
            hostname: "studio-gpu".into(),
            label: "rack-1".into(),
            state: "idle".into(),
            device: Device::Optix,
            target: String::new(),
            has_blood: false,
            extensions: Vec::new(),
        }],
        aliases: Default::default(),
    };
    property(r#gen::bytes_len(8), |_cx, bytes| {
        let suffix: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
        let selector = format!("missing-{suffix}");
        let err = roster.resolve(&selector).expect_err("unknown selector");
        assert!(err.message.contains("Available workers:"));
        assert!(err.message.contains(&worker_id));
        assert!(!err.message.contains(&selector));
        assert_eq!(
            err.details.unwrap()["available_workers"],
            serde_json::json!(["home", worker_id])
        );
    })
    .seed(0x5052_4632_0001)
    .property_id("P-RF-2")
    .title("unknown worker selectors list available workers without echoing the selector")
    .check();
}

struct DemandCheckingRenderer {
    demand: fs::File,
    payload: Vec<u8>,
    self_marker: std::path::PathBuf,
    peer_marker: std::path::PathBuf,
    overlapped: Arc<AtomicUsize>,
    local_priority_rejects: Arc<AtomicUsize>,
    calls: Arc<AtomicUsize>,
}

impl Renderer for DemandCheckingRenderer {
    fn busy(&self) -> bool {
        farm::local_priority(&self.demand)
    }

    async fn render(
        &self,
        _: Arc<tempfile::TempPath>,
        _: Recipe,
        _: Unit,
        _: CancellationToken,
    ) -> std::result::Result<Vec<u8>, Reason> {
        if farm::local_priority(&self.demand) {
            self.local_priority_rejects.fetch_add(1, Ordering::SeqCst);
            return Err(Reason::LocalPriority);
        }
        let _ = fs::write(&self.self_marker, b"1");
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        while !self.peer_marker.exists() && tokio::time::Instant::now() < deadline {
            if farm::local_priority(&self.demand) {
                self.local_priority_rejects.fetch_add(1, Ordering::SeqCst);
                return Err(Reason::LocalPriority);
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        if self.peer_marker.exists() {
            self.overlapped.store(1, Ordering::SeqCst);
        }
        // Hold briefly so the peer also observes us still inside `dispatch_render`.
        tokio::time::sleep(Duration::from_millis(100)).await;
        if farm::local_priority(&self.demand) {
            self.local_priority_rejects.fetch_add(1, Ordering::SeqCst);
            return Err(Reason::LocalPriority);
        }
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(self.payload.clone())
    }
}

/// P-DR-3: Concurrent bidirectional `render.frame --worker` (`A->B` and `B->A`)
/// across two separate host processes with distinct `BAKU_RUNTIME_DIR`s through
/// the full `HandlerRegistry` (`dispatch` -> `dispatch_render`) does not acquire
/// the local `foreground` demand lock, so neither co-located inbound worker
/// falsely yields with `local_priority`, while a true local foreground lock on
/// the peer's runtime root still asserts `local_priority`.
#[test]
fn p_dr_3_bidirectional_render_frame_worker_skips_local_foreground_lock() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let rt_a = dir.path().join("rt-a");
    let rt_b = dir.path().join("rt-b");
    fs::create_dir_all(&rt_a)?;
    fs::create_dir_all(&rt_b)?;
    // Pre-create both demand files so either peer can probe immediately.
    let _ = farm::demand_file(&rt_a)?;
    let _ = farm::demand_file(&rt_b)?;
    let marker_a = dir.path().join("a-in-flight");
    let marker_b = dir.path().join("b-in-flight");
    let out_ab = dir.path().join("a_to_b.png");
    let out_ba = dir.path().join("b_to_a.png");

    let exe = std::env::current_exe()?;
    let spawn_peer = |own_rt: &Path,
                      peer_rt: &Path,
                      self_marker: &Path,
                      peer_marker: &Path,
                      out_path: &Path,
                      role: &str| {
        std::process::Command::new(&exe)
            .args([
                "--ignored",
                "p_dr_3_bidirectional_render_frame_sentinel",
                "--test-threads=1",
            ])
            .env(ba_protocol::platform::ENV_RUNTIME_DIR, own_rt)
            .env("BAKU_TEST_PEER_RT", peer_rt)
            .env("BAKU_TEST_SELF_MARKER", self_marker)
            .env("BAKU_TEST_PEER_MARKER", peer_marker)
            .env("BAKU_TEST_OUT_PNG", out_path)
            .env("BAKU_TEST_PEER_ROLE", role)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
    };

    let child_a = spawn_peer(&rt_a, &rt_b, &marker_a, &marker_b, &out_ab, "a")?;
    let child_b = spawn_peer(&rt_b, &rt_a, &marker_b, &marker_a, &out_ba, "b")?;
    let res_a = child_a.wait_with_output()?;
    let res_b = child_b.wait_with_output()?;
    for (label, res) in [("A->B", &res_a), ("B->A", &res_b)] {
        let stdout = String::from_utf8_lossy(&res.stdout);
        let stderr = String::from_utf8_lossy(&res.stderr);
        ensure!(
            res.status.success() && stdout.contains("1 passed"),
            "{label} sentinel failed: status={:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
            res.status
        );
    }
    ensure!(fs::read(&out_ab)? == solid_png(16, 16, [200, 40, 60, 255]));
    ensure!(fs::read(&out_ba)? == solid_png(16, 16, [40, 120, 220, 255]));

    // Verify a true local foreground lock on B still makes B's inbound worker
    // report `local_priority` to A's Home.
    let res_local = std::process::Command::new(&exe)
        .args([
            "--ignored",
            "p_dr_3_local_foreground_yields_worker_sentinel",
            "--test-threads=1",
        ])
        .env(ba_protocol::platform::ENV_RUNTIME_DIR, &rt_b)
        .output()?;
    let stdout = String::from_utf8_lossy(&res_local.stdout);
    let stderr = String::from_utf8_lossy(&res_local.stderr);
    ensure!(
        res_local.status.success() && stdout.contains("1 passed"),
        "local foreground sentinel failed: status={:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
        res_local.status
    );
    Ok(())
}

#[test]
#[ignore = "sentinel: only run by p_dr_3_bidirectional_render_frame_worker_skips_local_foreground_lock"]
fn p_dr_3_bidirectional_render_frame_sentinel() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let peer_rt = std::path::PathBuf::from(std::env::var("BAKU_TEST_PEER_RT")?);
    let self_marker = std::path::PathBuf::from(std::env::var("BAKU_TEST_SELF_MARKER")?);
    let peer_marker = std::path::PathBuf::from(std::env::var("BAKU_TEST_PEER_MARKER")?);
    let out_path = std::path::PathBuf::from(std::env::var("BAKU_TEST_OUT_PNG")?);
    let role = std::env::var("BAKU_TEST_PEER_ROLE")?;
    let (rgba, generation, frame) = if role == "a" {
        ([200, 40, 60, 255], [0xD1; 16], 1)
    } else {
        ([40, 120, 220, 255], [0xD2; 16], 2)
    };
    let expected_png = solid_png(16, 16, rgba);

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(3)
        .enable_all()
        .build()?;
    let net = Network {
        loopback: true,
        ..Default::default()
    };
    let overlapped = Arc::new(AtomicUsize::new(0));
    let rejects = Arc::new(AtomicUsize::new(0));
    let calls = Arc::new(AtomicUsize::new(0));

    let (home, server, peer_worker, serve_task) = rt.block_on(async {
        let home = Home::new(
            Trust::open(&dir.path().join("home"), Role::Home)?,
            dir.path().join("runs"),
            vec![COHORT],
        )?;
        let server = home.listen(net).await?;
        let peer_worker = Arc::new(
            Worker::bind(
                Trust::open(&dir.path().join("peer-worker"), Role::Worker)?,
                net,
                dir.path().join("cache"),
                COHORT,
                DemandCheckingRenderer {
                    demand: farm::demand_file(&peer_rt)?,
                    payload: expected_png.clone(),
                    self_marker,
                    peer_marker,
                    overlapped: overlapped.clone(),
                    local_priority_rejects: rejects.clone(),
                    calls: calls.clone(),
                },
            )
            .await?
            .with_hostname("remote-peer".into()),
        );
        let ticket = home
            .host(peer_worker.id(), generation, server.address()?)?
            .context("ticket for peer worker")?;
        let sess = peer_worker.connect(Some(&ticket.encode())).await?;
        let pw = peer_worker.clone();
        let task = tokio::spawn(async move { pw.serve(sess).await });
        tokio::time::timeout(Duration::from_secs(15), async {
            while !home.ready(generation, Device::Cpu) {
                tokio::task::yield_now().await;
            }
        })
        .await?;
        Ok::<_, anyhow::Error>((home, server, peer_worker, task))
    })?;

    render_plan::install(Some(Box::new(LoopbackClient {
        rt: rt.handle().clone(),
        home: home.clone(),
        generation,
    })));
    let _reset = ResetFarmClient;
    let mut reg = ba_commands::HandlerRegistry::new();
    ba_commands::handlers::render::register(&mut reg);
    let specs = ba_spec::SpecRegistry::load_all();
    let mut eng = NativeEngine::new()?;
    eng.rna_set_str("scene.render.engine", "CYCLES")?;
    eng.rna_set_str("scene.render.image_settings.color_mode", "RGBA")?;
    let mut state = SessionState::new(format!("dual-{role}"));
    let mut cfg = BaConfig {
        farm: true,
        ..Default::default()
    };
    let params = serde_json::json!({
        "frame": frame,
        "path": out_path,
        "width": 16,
        "height": 16,
        "samples": 4,
        "engine": "CYCLES",
        "device": "CPU",
        "worker": peer_worker.id().to_string(),
        "attach": "none",
        "view": {"location": [0, -5, 2], "target": [0, 0, 0]},
    });
    let res = reg
        .dispatch("render.frame", &params, &mut eng, &mut state, &mut cfg, &specs)
        .map_err(|e| anyhow::anyhow!("{}: {}", e.code.as_str(), e.message))?;
    ensure!(res["path"].as_str().is_some());
    ensure!(
        rejects.load(Ordering::SeqCst) == 0,
        "unexpected local_priority rejections on {role}: {}",
        rejects.load(Ordering::SeqCst)
    );
    ensure!(calls.load(Ordering::SeqCst) == 1);
    ensure!(
        overlapped.load(Ordering::SeqCst) == 1,
        "expected {role} render to overlap concurrently with peer render"
    );

    rt.block_on(async {
        let _ = peer_worker.shutdown().await;
        let _ = serve_task.await;
        drop(server);
    });
    Ok(())
}

#[test]
#[ignore = "sentinel: only run by p_dr_3_bidirectional_render_frame_worker_skips_local_foreground_lock"]
fn p_dr_3_local_foreground_yields_worker_sentinel() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let rt_root = ba_protocol::platform::runtime_dir();
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?;
    let net = Network {
        loopback: true,
        ..Default::default()
    };
    let generation = [0xD3; 16];
    let (home, server, worker, task) = rt.block_on(async {
        let home = Home::new(
            Trust::open(&dir.path().join("home"), Role::Home)?,
            dir.path().join("runs"),
            vec![COHORT],
        )?;
        let server = home.listen(net).await?;
        let worker = Arc::new(
            Worker::bind(
                Trust::open(&dir.path().join("worker"), Role::Worker)?,
                net,
                dir.path().join("cache"),
                COHORT,
                DemandCheckingRenderer {
                    demand: farm::demand_file(&rt_root)?,
                    payload: solid_png(16, 16, [1, 2, 3, 255]),
                    self_marker: dir.path().join("unused-self"),
                    peer_marker: dir.path().join("unused-peer"),
                    overlapped: Arc::new(AtomicUsize::new(0)),
                    local_priority_rejects: Arc::new(AtomicUsize::new(0)),
                    calls: Arc::new(AtomicUsize::new(0)),
                },
            )
            .await?,
        );
        let ticket = home
            .host(worker.id(), generation, server.address()?)?
            .context("ticket")?;
        let sess = worker.connect(Some(&ticket.encode())).await?;
        let w = worker.clone();
        let task = tokio::spawn(async move { w.serve(sess).await });
        tokio::time::timeout(Duration::from_secs(15), async {
            while !home.ready(generation, Device::Cpu) {
                tokio::task::yield_now().await;
            }
        })
        .await?;
        Ok::<_, anyhow::Error>((home, server, worker, task))
    })?;

    let probe = farm::demand_file(&rt_root)?;
    ensure!(!farm::local_priority(&probe));
    let local_guard = farm::foreground()?;
    ensure!(farm::local_priority(&probe));
    rt.block_on(async {
        tokio::time::timeout(Duration::from_secs(10), async {
            while home.snapshot()["workers"][1]["reason"] != "local_priority" {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .context("worker must report local_priority while local foreground lock is held")?;
        Ok::<_, anyhow::Error>(())
    })?;
    drop(local_guard);
    ensure!(!farm::local_priority(&probe));

    rt.block_on(async {
        let _ = worker.shutdown().await;
        let _ = task.await;
        drop(server);
    });
    Ok(())
}