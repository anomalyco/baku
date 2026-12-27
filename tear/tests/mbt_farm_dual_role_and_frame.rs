//! P-DR-1..2 & P-RF-1..2: Tear coverage for dual-role Home+Worker installations
//! (concurrent outbound + inbound jobs sharing `gpu_slot` and foreground demand
//! with zero role conflict) and `render.frame --worker` / `--farm` remote
//! single-still dispatch (PNG, OPEN_EXR, auto-select, and unknown-worker errors).

use anyhow::{Context, Result, bail, ensure};
use ba_commands::{
    CommandContext, NativeEngine, SessionState, handlers::render::handle_frame, render_plan,
};
use ba_daemon::farm::{is_other_role_active, redact_ticket_error, resolve_role_endpoints};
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
        self.roster_for(None)
    }

    fn roster_for(&self, waiter: Option<[u8; 16]>) -> std::result::Result<Roster, &'static str> {
        Ok(self.home.roster_for(self.generation, waiter))
    }

    fn queue_worker(
        &self,
        worker_id: &str,
        waiter: [u8; 16],
    ) -> std::result::Result<usize, &'static str> {
        self.home
            .enqueue_waiter(self.generation, worker_id, waiter)
            .ok_or("unknown_offline_or_unauthorized")
    }

    fn release_worker_waiter(&self, worker_id: &str, waiter: [u8; 16]) {
        self.home.release_waiter(self.generation, worker_id, waiter);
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
        self.run_as_waiter(spec, scene, lane, None)
    }

    fn run_as_waiter(
        &self,
        spec: &RunSpec,
        scene: &[u8],
        lane: &mut dyn RenderLane,
        waiter: Option<[u8; 16]>,
    ) -> std::result::Result<Outcome, CommandError> {
        let mut run =
            match self
                .home
                .start_as_waiter(spec.clone(), self.generation, scene.to_vec(), waiter)
            {
                Ok(Some(run)) => run,
                Ok(None) => {
                    if let Some(worker_id) = &spec.worker
                        && let Some(reason) = self.home.pinned_worker_transient_reason_for(
                            self.generation,
                            spec,
                            waiter,
                        )
                    {
                        return Err(CommandError::new(ErrorCode::InvalidState, reason)
                            .with_details(serde_json::json!({
                                "reason": reason,
                                "worker": worker_id,
                            })));
                    }
                    return Ok(Outcome::Local("worker_unavailable"));
                }
                Err(e) => {
                    return Err(CommandError::new(ErrorCode::InvalidState, format!("{e:#}")));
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
                        let mut err = CommandError::new(ErrorCode::InvalidState, format!("{e:#}"));
                        if let Some(refusal) = run.refusal() {
                            err = err.with_details(refusal);
                        }
                        return Err(err);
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
        ensure!(
            err.message.contains("Available workers:"),
            "{}",
            err.message
        );
        ensure!(err.message.contains(&worker_id), "{}", err.message);
        ensure!(
            !err.message.contains(bad),
            "must not echo selector: {}",
            err.message
        );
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
        offline: Vec::new(),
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
        .dispatch(
            "render.frame",
            &params,
            &mut eng,
            &mut state,
            &mut cfg,
            &specs,
        )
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

struct GatedRenderer {
    payload: Vec<u8>,
    hold_first: Arc<std::sync::atomic::AtomicBool>,
    first_started: Arc<std::sync::atomic::AtomicBool>,
    release_first: Arc<tokio::sync::Notify>,
    yield_next: Arc<std::sync::atomic::AtomicBool>,
    local_busy: Arc<std::sync::atomic::AtomicBool>,
    started_frames: Arc<Mutex<Vec<i32>>>,
    finished_frames: Arc<Mutex<Vec<i32>>>,
    in_flight: Arc<AtomicUsize>,
    peak: Arc<AtomicUsize>,
}

impl Renderer for GatedRenderer {
    fn busy(&self) -> bool {
        self.local_busy.load(Ordering::SeqCst)
    }

    async fn render(
        &self,
        _: Arc<tempfile::TempPath>,
        _: Recipe,
        unit: Unit,
        _: CancellationToken,
    ) -> std::result::Result<Vec<u8>, Reason> {
        if self.yield_next.swap(false, Ordering::SeqCst) {
            self.local_busy.store(true, Ordering::SeqCst);
            return Err(Reason::LocalPriority);
        }
        let cur = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak.fetch_max(cur, Ordering::SeqCst);
        self.started_frames.lock().unwrap().push(unit.frame);
        if self.hold_first.swap(false, Ordering::SeqCst) {
            let notified = self.release_first.notified();
            self.first_started.store(true, Ordering::SeqCst);
            notified.await;
        }
        self.finished_frames.lock().unwrap().push(unit.frame);
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
        Ok(self.payload.clone())
    }
}

fn run_frame_on_thread(
    rt_handle: tokio::runtime::Handle,
    home: Home,
    generation: ba_farm::Id,
    session_name: &str,
    params: serde_json::Value,
) -> std::result::Result<serde_json::Value, CommandError> {
    render_plan::install(Some(Box::new(LoopbackClient {
        rt: rt_handle,
        home,
        generation,
    })));
    let _reset = ResetFarmClient;
    let mut eng = NativeEngine::new().expect("engine");
    eng.rna_set_str("scene.render.engine", "CYCLES").unwrap();
    eng.rna_set_str("scene.render.image_settings.color_mode", "RGBA")
        .unwrap();
    let mut state = SessionState::new(session_name);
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
    handle_frame(&mut ctx, &params)
}

/// P-RF-3: Two concurrent `render.frame --worker <W>` calls against a
/// single-slot loopback worker both succeed in order (second queues until the
/// first completes), `--no-wait` fails fast with `worker_busy`, and a
/// mid-render `local_priority` preemption waits and retries cleanly by default
/// (while `--no-wait` fails fast with `local_priority`).
#[test]
fn p_rf_3_render_frame_queues_on_busy_worker_retries_local_priority_and_honors_no_wait()
-> Result<()> {
    let dir = tempfile::tempdir()?;
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()?;
    let net = Network {
        loopback: true,
        ..Default::default()
    };
    let expected_png = solid_png(16, 16, [44, 130, 220, 255]);
    let hold_first = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let first_started = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let release_first = Arc::new(tokio::sync::Notify::new());
    let yield_next = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let local_busy = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let started_frames = Arc::new(Mutex::new(Vec::new()));
    let finished_frames = Arc::new(Mutex::new(Vec::new()));
    let in_flight = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let generation = [0xD4; 16];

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
                GatedRenderer {
                    payload: expected_png.clone(),
                    hold_first: hold_first.clone(),
                    first_started: first_started.clone(),
                    release_first: release_first.clone(),
                    yield_next: yield_next.clone(),
                    local_busy: local_busy.clone(),
                    started_frames: started_frames.clone(),
                    finished_frames: finished_frames.clone(),
                    in_flight: in_flight.clone(),
                    peak: peak.clone(),
                },
            )
            .await?
            .with_hostname("queue-gpu".into()),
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

    let frame_params = |frame: i32, path: &Path, no_wait: bool| {
        serde_json::json!({
            "frame": frame,
            "path": path,
            "width": 16,
            "height": 16,
            "samples": 4,
            "engine": "CYCLES",
            "device": "CPU",
            "worker": "queue-gpu",
            "no_wait": no_wait,
            "attach": "none",
            "view": {"location": [0, -5, 2], "target": [0, 0, 0]},
        })
    };

    // 1. Start frame 1 and wait until the worker is actively holding it.
    let out1 = dir.path().join("f1.png");
    let h1 = {
        let handle = rt.handle().clone();
        let home = home.clone();
        let params = frame_params(1, &out1, false);
        std::thread::spawn(move || run_frame_on_thread(handle, home, generation, "q1", params))
    };
    let deadline = std::time::Instant::now() + Duration::from_secs(15);
    while !first_started.load(Ordering::SeqCst) {
        ensure!(
            std::time::Instant::now() < deadline,
            "frame 1 did not start"
        );
        std::thread::sleep(Duration::from_millis(10));
    }

    // 2. While frame 1 is running, --no-wait fails fast with worker_busy.
    let out_nowait = dir.path().join("nowait.png");
    let err = run_frame_on_thread(
        rt.handle().clone(),
        home.clone(),
        generation,
        "q-nowait",
        frame_params(99, &out_nowait, true),
    )
    .expect_err("--no-wait must fail fast on busy worker");
    ensure!(
        err.details.as_ref().and_then(|d| d["reason"].as_str()) == Some("worker_busy"),
        "expected worker_busy, got {err:?}"
    );
    ensure!(!out_nowait.exists());

    // 3. Start frame 2 concurrently (default wait = true); it queues behind frame 1.
    let out2 = dir.path().join("f2.png");
    let h2 = {
        let handle = rt.handle().clone();
        let home = home.clone();
        let params = frame_params(2, &out2, false);
        std::thread::spawn(move || run_frame_on_thread(handle, home, generation, "q2", params))
    };
    std::thread::sleep(Duration::from_millis(120));
    ensure!(
        !h2.is_finished(),
        "frame 2 should still be queued while frame 1 runs"
    );
    ensure!(*started_frames.lock().unwrap() == vec![1]);

    // Release frame 1; both frame 1 and frame 2 must complete cleanly in order.
    release_first.notify_waiters();
    let r1 = h1.join().expect("h1 join").expect("frame 1 ok");
    let r2 = h2.join().expect("h2 join").expect("frame 2 ok");
    ensure!(r1["frame"] == 1 && r2["frame"] == 2);
    ensure!(fs::read(&out1)? == expected_png);
    ensure!(fs::read(&out2)? == expected_png);
    ensure!(*started_frames.lock().unwrap() == vec![1, 2]);
    ensure!(*finished_frames.lock().unwrap() == vec![1, 2]);
    ensure!(peak.load(Ordering::SeqCst) == 1);

    // Wait for worker to return to idle before the local_priority tests.
    let deadline = std::time::Instant::now() + Duration::from_secs(15);
    while !home.ready(generation, Device::Cpu) {
        ensure!(
            std::time::Instant::now() < deadline,
            "worker did not return idle"
        );
        std::thread::sleep(Duration::from_millis(10));
    }

    // 4. Mid-render local_priority preemption waits for local work to clear and retries.
    yield_next.store(true, Ordering::SeqCst);
    let busy_flag = local_busy.clone();
    let clearer = std::thread::spawn(move || {
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while !busy_flag.load(Ordering::SeqCst) && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        std::thread::sleep(Duration::from_millis(150));
        busy_flag.store(false, Ordering::SeqCst);
    });
    let out3 = dir.path().join("f3.png");
    let r3 = run_frame_on_thread(
        rt.handle().clone(),
        home.clone(),
        generation,
        "q3",
        frame_params(3, &out3, false),
    )
    .expect("frame 3 should retry and succeed after local_priority");
    clearer.join().expect("clearer join");
    ensure!(r3["frame"] == 3);
    ensure!(fs::read(&out3)? == expected_png);

    // Wait for worker to return to idle, then confirm --no-wait fails fast on local_priority.
    let deadline = std::time::Instant::now() + Duration::from_secs(15);
    while !home.ready(generation, Device::Cpu) {
        ensure!(
            std::time::Instant::now() < deadline,
            "worker did not return idle"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    yield_next.store(true, Ordering::SeqCst);
    let out4 = dir.path().join("f4.png");
    let err4 = run_frame_on_thread(
        rt.handle().clone(),
        home.clone(),
        generation,
        "q4",
        frame_params(4, &out4, true),
    )
    .expect_err("--no-wait must fail fast on local_priority");
    local_busy.store(false, Ordering::SeqCst);
    ensure!(
        err4.details.as_ref().and_then(|d| d["reason"].as_str()) == Some("local_priority"),
        "expected local_priority, got {err4:?}"
    );
    ensure!(!out4.exists());

    rt.block_on(async {
        serve_task.abort();
        let _ = serve_task.await;
        worker.shutdown().await?;
        server.shutdown().await?;
        Ok::<_, anyhow::Error>(())
    })?;
    Ok(())
}

struct ForbiddenLocalExecutor {
    calls: Arc<AtomicUsize>,
}

impl ba_commands::render_executor::RenderExecutor for ForbiddenLocalExecutor {
    fn reserve(&mut self, _: &BaConfig) -> std::result::Result<bool, CommandError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Err(CommandError::new(
            ErrorCode::InvalidState,
            "CUDA: ba-cycles-worker: requested device unavailable: HIP",
        ))
    }
    fn configure(&mut self, _: &str) -> std::result::Result<(), CommandError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Err(CommandError::new(
            ErrorCode::InvalidState,
            "unexpected local renderer configure",
        ))
    }
    fn execute(
        &mut self,
        _: ba_commands::render_executor::Task,
    ) -> std::result::Result<ba_commands::render_executor::Outcome, CommandError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Err(CommandError::new(
            ErrorCode::InvalidState,
            "unexpected local renderer execute",
        ))
    }
    fn tick(&mut self) {}
    fn supports_direct_cycles(&self) -> bool {
        true
    }
    fn prepare_direct_cycles(
        &mut self,
        _: &mut NativeEngine,
        _: &BaConfig,
    ) -> std::result::Result<String, CommandError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Err(CommandError::new(
            ErrorCode::InvalidState,
            "CUDA: ba-cycles-worker: requested device unavailable: HIP",
        ))
    }
    fn identity(&self) -> Option<serde_json::Value> {
        None
    }
}

struct ResetRenderExecutor;
impl Drop for ResetRenderExecutor {
    fn drop(&mut self) {
        ba_commands::render_executor::install(None);
    }
}

fn seq_frame_png(frame: i32) -> Vec<u8> {
    let r = (frame.unsigned_abs() as u8)
        .wrapping_mul(29)
        .wrapping_add(17);
    let g = (frame.unsigned_abs() as u8)
        .wrapping_mul(53)
        .wrapping_add(71);
    solid_png(16, 16, [r, g, 190, 255])
}

struct SequenceGatedRenderer {
    hold_first: Arc<std::sync::atomic::AtomicBool>,
    first_started: Arc<std::sync::atomic::AtomicBool>,
    release_first: Arc<tokio::sync::Notify>,
    yield_on_frame: Arc<Mutex<Option<i32>>>,
    local_busy: Arc<std::sync::atomic::AtomicBool>,
    finished_frames: Arc<Mutex<Vec<i32>>>,
}

impl Renderer for SequenceGatedRenderer {
    fn busy(&self) -> bool {
        self.local_busy.load(Ordering::SeqCst)
    }

    async fn render(
        &self,
        _: Arc<tempfile::TempPath>,
        _: Recipe,
        unit: Unit,
        _: CancellationToken,
    ) -> std::result::Result<Vec<u8>, Reason> {
        let should_yield = {
            let mut slot = self.yield_on_frame.lock().unwrap();
            if *slot == Some(unit.frame) {
                *slot = None;
                true
            } else {
                false
            }
        };
        if should_yield {
            self.local_busy.store(true, Ordering::SeqCst);
            return Err(Reason::LocalPriority);
        }
        if self.hold_first.swap(false, Ordering::SeqCst) {
            let notified = self.release_first.notified();
            self.first_started.store(true, Ordering::SeqCst);
            notified.await;
        }
        self.finished_frames.lock().unwrap().push(unit.frame);
        Ok(seq_frame_png(unit.frame))
    }
}

fn run_sequence_on_thread(
    rt_handle: tokio::runtime::Handle,
    home: Home,
    generation: ba_farm::Id,
    session_name: &str,
    local_exec_calls: Arc<AtomicUsize>,
    params: serde_json::Value,
) -> std::result::Result<serde_json::Value, CommandError> {
    render_plan::install(Some(Box::new(LoopbackClient {
        rt: rt_handle,
        home,
        generation,
    })));
    let _reset_farm = ResetFarmClient;
    ba_commands::render_executor::install(Some(Box::new(ForbiddenLocalExecutor {
        calls: local_exec_calls,
    })));
    let _reset_exec = ResetRenderExecutor;

    let mut reg = ba_commands::HandlerRegistry::new();
    ba_commands::handlers::render::register(&mut reg);
    let mut eng = NativeEngine::new().expect("engine");
    eng.rna_set_str("scene.render.engine", "CYCLES").unwrap();
    eng.rna_set_str("scene.render.image_settings.file_format", "PNG")
        .unwrap();
    eng.rna_set_str("scene.render.image_settings.color_mode", "RGBA")
        .unwrap();
    eng.set_gpu_enabled(false);
    let mut state = SessionState::new(session_name);
    let mut cfg = BaConfig {
        farm: true,
        ..Default::default()
    };
    let specs = ba_spec::SpecRegistry::load_all();
    let res = reg.dispatch(
        "render.sequence",
        &params,
        &mut eng,
        &mut state,
        &mut cfg,
        &specs,
    );
    assert!(
        !eng.gpu_enabled(),
        "remote-only render.sequence must restore author gpu_enabled"
    );
    res
}

/// P-RS-1: `render.sequence --worker <W>` (including `--device GPU` with a
/// local `RenderExecutor` installed) never spawns a local renderer or renders
/// any frame on Home, waits cleanly on `worker_busy`, retries cleanly on
/// mid-sequence `local_priority` while reusing already-verified frames, and
/// honors `--no-wait` with exact `worker_busy` / `local_priority` errors (never
/// a misleading missing-GPU error).
#[test]
fn p_rs_1_render_sequence_worker_waits_retries_reuses_verified_and_never_spawns_local() -> Result<()>
{
    let dir = tempfile::tempdir()?;
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()?;
    let net = Network {
        loopback: true,
        ..Default::default()
    };
    let gpu_device = if cfg!(target_os = "macos") {
        Device::Metal
    } else {
        Device::Optix
    };
    let gpu_cohort = Cohort {
        abi: [31; 32],
        profile: [32; 32],
        device: gpu_device,
    };
    let hold_first = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let first_started = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let release_first = Arc::new(tokio::sync::Notify::new());
    let yield_on_frame = Arc::new(Mutex::new(None));
    let local_busy = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let finished_frames = Arc::new(Mutex::new(Vec::new()));
    let local_exec_calls = Arc::new(AtomicUsize::new(0));
    let generation = [0xE5; 16];

    let (home, server, worker, serve_task) = rt.block_on(async {
        let home = Home::new(
            Trust::open(&dir.path().join("home"), Role::Home)?,
            dir.path().join("runs"),
            vec![gpu_cohort],
        )?;
        let server = home.listen(net).await?;
        let worker = Arc::new(
            Worker::bind(
                Trust::open(&dir.path().join("worker"), Role::Worker)?,
                net,
                dir.path().join("cache"),
                gpu_cohort,
                SequenceGatedRenderer {
                    hold_first: hold_first.clone(),
                    first_started: first_started.clone(),
                    release_first: release_first.clone(),
                    yield_on_frame: yield_on_frame.clone(),
                    local_busy: local_busy.clone(),
                    finished_frames: finished_frames.clone(),
                },
            )
            .await?
            .with_hostname("seq-gpu".into()),
        );
        let ticket = home
            .host(worker.id(), generation, server.address()?)?
            .context("invite")?;
        let session = worker.connect(Some(&ticket.encode())).await?;
        let peer = worker.clone();
        let task = tokio::spawn(async move { peer.serve(session).await });
        tokio::time::timeout(Duration::from_secs(15), async {
            while !home.ready(generation, gpu_device) {
                tokio::task::yield_now().await;
            }
        })
        .await?;
        Ok::<_, anyhow::Error>((home, server, worker, task))
    })?;

    let seq_params = |frames: &[i32], out_dir: &Path, no_wait: bool| {
        serde_json::json!({
            "frames": frames,
            "out_dir": out_dir,
            "width": 16,
            "height": 16,
            "samples": 2,
            "chunk_size": 1,
            "engine": "CYCLES",
            "device": "GPU",
            "worker": "seq-gpu",
            "no_wait": no_wait,
        })
    };

    // 1. Hold the remote worker busy with a separate broker run (representing a
    //    second session daemon; avoids sharing the process-global stdout/stderr
    //    CaptureLock inside `handle_sequence` within a single test process).
    let blocker_spec = RunSpec {
        worker: Some(worker.id().to_string()),
        calibration: Default::default(),
        session: "s1".into(),
        job: None,
        frames: vec![1, 2],
        chunk_size: 1,
        recipe: Recipe {
            product: Product::Sequence,
            device: gpu_device,
            width: 16,
            height: 16,
            percentage: 100,
            samples: 2,
        },
        extensions: Default::default(),
    };
    let mut blocker_run = home
        .start(blocker_spec, generation, b"BLENDER-v300".to_vec())?
        .context("blocker run must start on idle worker")?;
    let h1 = rt.spawn(async move {
        let mut verified = Vec::new();
        loop {
            match blocker_run.next().await? {
                Event::Verified { unit, .. } => verified.push(unit.frame),
                Event::Complete => return Ok::<_, anyhow::Error>(verified),
                Event::Render { .. } => bail!("unexpected local render in blocker run"),
            }
        }
    });
    let deadline = std::time::Instant::now() + Duration::from_secs(15);
    while !first_started.load(Ordering::SeqCst) {
        ensure!(
            std::time::Instant::now() < deadline,
            "blocker frame 1 did not start"
        );
        std::thread::sleep(Duration::from_millis(10));
    }

    // 2. While busy, --no-wait fails fast with exact worker_busy (not a GPU error) and 0 files.
    let out_nowait_busy = dir.path().join("seq-nowait-busy");
    let err_busy = run_sequence_on_thread(
        rt.handle().clone(),
        home.clone(),
        generation,
        "s-nowait-busy",
        local_exec_calls.clone(),
        seq_params(&[5, 6], &out_nowait_busy, true),
    )
    .expect_err("--no-wait must fail fast on busy worker");
    ensure!(
        err_busy.details.as_ref().and_then(|d| d["reason"].as_str()) == Some("worker_busy"),
        "expected worker_busy, got {err_busy:?}"
    );
    ensure!(fs::read_dir(&out_nowait_busy)?.next().is_none());

    // 3. Concurrent sequence [3, 4] waits politely until blocker [1, 2] completes.
    let out2 = dir.path().join("seq2");
    let h2 = {
        let handle = rt.handle().clone();
        let home = home.clone();
        let exec_calls = local_exec_calls.clone();
        let params = seq_params(&[3, 4], &out2, false);
        std::thread::spawn(move || {
            run_sequence_on_thread(handle, home, generation, "s2", exec_calls, params)
        })
    };
    std::thread::sleep(Duration::from_millis(120));
    ensure!(
        !h2.is_finished(),
        "seq2 should remain queued while blocker holds worker"
    );
    release_first.notify_waiters();
    let blocker_frames = rt.block_on(h1)??;
    ensure!(blocker_frames == vec![1, 2], "got {blocker_frames:?}");
    let r2 = h2.join().expect("h2 join").expect("seq2 ok");
    ensure!(r2["frame_count"] == 2);
    for f in [3, 4] {
        ensure!(fs::read(out2.join(format!("frame_{f:04}.png")))? == seq_frame_png(f));
    }

    // Wait for worker to return idle.
    let deadline = std::time::Instant::now() + Duration::from_secs(15);
    while !home.ready(generation, gpu_device) {
        ensure!(
            std::time::Instant::now() < deadline,
            "worker did not return idle"
        );
        std::thread::sleep(Duration::from_millis(10));
    }

    // 4. Mid-sequence local_priority preemption on frame 11 (after frame 10 is
    //    verified): waits for local work to clear, retries only [11, 12], and
    //    delivers all 3 verified frames without re-rendering frame 10.
    finished_frames.lock().unwrap().clear();
    *yield_on_frame.lock().unwrap() = Some(11);
    let busy_flag = local_busy.clone();
    let clearer = std::thread::spawn(move || {
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while !busy_flag.load(Ordering::SeqCst) && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        std::thread::sleep(Duration::from_millis(150));
        busy_flag.store(false, Ordering::SeqCst);
    });
    let out3 = dir.path().join("seq3");
    let r3 = run_sequence_on_thread(
        rt.handle().clone(),
        home.clone(),
        generation,
        "s3",
        local_exec_calls.clone(),
        seq_params(&[10, 11, 12], &out3, false),
    )
    .expect("seq3 must wait and retry after mid-sequence local_priority");
    clearer.join().expect("clearer join");
    ensure!(r3["frame_count"] == 3);
    for f in [10, 11, 12] {
        ensure!(fs::read(out3.join(format!("frame_{f:04}.png")))? == seq_frame_png(f));
    }
    let rendered = finished_frames.lock().unwrap().clone();
    ensure!(
        rendered == vec![10, 11, 12],
        "expected verified frame 10 to be reused (each frame rendered once), got {rendered:?}"
    );

    // 5. Wait for idle, then confirm --no-wait fails fast with exact local_priority
    //    (not a missing-GPU error) and writes 0 output files.
    let deadline = std::time::Instant::now() + Duration::from_secs(15);
    while !home.ready(generation, gpu_device) {
        ensure!(
            std::time::Instant::now() < deadline,
            "worker did not return idle"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    *yield_on_frame.lock().unwrap() = Some(20);
    let out4 = dir.path().join("seq4-nowait");
    let err_lp = run_sequence_on_thread(
        rt.handle().clone(),
        home.clone(),
        generation,
        "s4",
        local_exec_calls.clone(),
        seq_params(&[20, 21], &out4, true),
    )
    .expect_err("--no-wait must fail fast on local_priority");
    local_busy.store(false, Ordering::SeqCst);
    ensure!(
        err_lp.details.as_ref().and_then(|d| d["reason"].as_str()) == Some("local_priority"),
        "expected local_priority, got {err_lp:?}"
    );
    ensure!(fs::read_dir(&out4)?.next().is_none());

    // Zero local renderer reservations, probes, or executions across every run.
    ensure!(
        local_exec_calls.load(Ordering::SeqCst) == 0,
        "local RenderExecutor must never be invoked for render.sequence --worker (calls={})",
        local_exec_calls.load(Ordering::SeqCst)
    );

    rt.block_on(async {
        serve_task.abort();
        let _ = serve_task.await;
        worker.shutdown().await?;
        server.shutdown().await?;
        Ok::<_, anyhow::Error>(())
    })?;
    Ok(())
}

struct RestartingRenderer {
    hold_frame: Arc<Mutex<Option<i32>>>,
    held_started: Arc<std::sync::atomic::AtomicBool>,
    finished_frames: Arc<Mutex<Vec<i32>>>,
}

impl Renderer for RestartingRenderer {
    fn busy(&self) -> bool {
        false
    }

    async fn render(
        &self,
        _: Arc<tempfile::TempPath>,
        _: Recipe,
        unit: Unit,
        cancel: CancellationToken,
    ) -> std::result::Result<Vec<u8>, Reason> {
        let should_hold = {
            let mut slot = self.hold_frame.lock().unwrap();
            if *slot == Some(unit.frame) {
                *slot = None;
                true
            } else {
                false
            }
        };
        if should_hold {
            self.held_started.store(true, Ordering::SeqCst);
            cancel.cancelled().await;
            return Err(Reason::Cancelled);
        }
        self.finished_frames.lock().unwrap().push(unit.frame);
        Ok(seq_frame_png(unit.frame))
    }
}

type SpawnedWorker = Result<(
    Arc<Worker<RestartingRenderer>>,
    tokio::task::JoinHandle<Result<()>>,
)>;

/// P-RS-2: When a paired pinned worker `<W>` disconnects / restarts cleanly
/// mid-sequence (after completing frame 10 of `[10, 11, 12]`),
/// `render.sequence --worker <W>` waits politely for `<W>` to reconnect using
/// its persisted trust identity, reuses verified frame 10, renders frames 11–12
/// on the reconnected `<W>`, renders 0 local frames on Home, waits when a new
/// call targets a known offline paired worker by hostname, and fails fast for
/// unknown/unpaired worker names or with `--no-wait`.
#[test]
fn p_rs_2_render_sequence_worker_survives_disconnect_restart_and_rejects_unknown() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()?;
    let net = Network {
        loopback: true,
        ..Default::default()
    };
    let gpu_device = if cfg!(target_os = "macos") {
        Device::Metal
    } else {
        Device::Optix
    };
    let gpu_cohort = Cohort {
        abi: [41; 32],
        profile: [42; 32],
        device: gpu_device,
    };
    let worker_trust_dir = dir.path().join("worker");
    let worker_cache_dir = dir.path().join("cache");
    let hold_frame = Arc::new(Mutex::new(None));
    let held_started = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let finished_frames = Arc::new(Mutex::new(Vec::new()));
    let local_exec_calls = Arc::new(AtomicUsize::new(0));
    let generation = [0xF6; 16];

    let spawn_worker = |ticket: Option<String>, home: &Home| -> SpawnedWorker {
        let trust_dir = worker_trust_dir.clone();
        let cache_dir = worker_cache_dir.clone();
        let hold_frame = hold_frame.clone();
        let held_started = held_started.clone();
        let finished_frames = finished_frames.clone();
        let home = home.clone();
        rt.block_on(async move {
            let worker = Arc::new(
                Worker::bind(
                    Trust::open(&trust_dir, Role::Worker)?,
                    net,
                    cache_dir,
                    gpu_cohort,
                    RestartingRenderer {
                        hold_frame,
                        held_started,
                        finished_frames,
                    },
                )
                .await?
                .with_hostname("restart-gpu".into()),
            );
            let session = worker.connect(ticket.as_deref()).await?;
            let peer = worker.clone();
            let task = tokio::spawn(async move { peer.serve(session).await });
            tokio::time::timeout(Duration::from_secs(15), async {
                while !home.ready(generation, gpu_device) {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await?;
            Ok((worker, task))
        })
    };

    let (home, server, worker_id, ticket_str) = rt.block_on(async {
        let home = Home::new(
            Trust::open(&dir.path().join("home"), Role::Home)?,
            dir.path().join("runs"),
            vec![gpu_cohort],
        )?;
        let server = home.listen(net).await?;
        let wt = Trust::open(&worker_trust_dir, Role::Worker)?;
        let wid = wt.id();
        drop(wt);
        let ticket = home
            .host(wid, generation, server.address()?)?
            .context("invite")?;
        Ok::<_, anyhow::Error>((home, server, wid.to_string(), ticket.encode()))
    })?;

    let (worker1, task1) = spawn_worker(Some(ticket_str), &home)?;

    let seq_params = |worker_sel: &str, frames: &[i32], out_dir: &Path, no_wait: bool| {
        serde_json::json!({
            "frames": frames,
            "out_dir": out_dir,
            "width": 16,
            "height": 16,
            "samples": 2,
            "chunk_size": 1,
            "engine": "CYCLES",
            "device": "GPU",
            "worker": worker_sel,
            "no_wait": no_wait,
        })
    };

    // 1. Unknown/unpaired worker names fail immediately even with no_wait = false.
    for bad in ["no-such-worker", "deadbeef"] {
        let bad_out = dir.path().join(format!("bad-{bad}"));
        let err = run_sequence_on_thread(
            rt.handle().clone(),
            home.clone(),
            generation,
            "s-unknown",
            local_exec_calls.clone(),
            seq_params(bad, &[1, 2], &bad_out, false),
        )
        .expect_err("unknown worker must fail immediately");
        ensure!(
            err.details.as_ref().and_then(|d| d["reason"].as_str())
                == Some("unknown_offline_or_unauthorized"),
            "expected unknown_offline_or_unauthorized for {bad}, got {err:?}"
        );
        ensure!(fs::read_dir(&bad_out)?.next().is_none());
    }

    // 2. Start [10, 11, 12]; once frame 10 finishes and frame 11 is in flight,
    //    shut down worker1 cleanly (daemon restart / disconnect).
    *hold_frame.lock().unwrap() = Some(11);
    let out1 = dir.path().join("seq-restart");
    let h1 = {
        let handle = rt.handle().clone();
        let home = home.clone();
        let exec_calls = local_exec_calls.clone();
        let params = seq_params("restart-gpu", &[10, 11, 12], &out1, false);
        std::thread::spawn(move || {
            run_sequence_on_thread(handle, home, generation, "s-restart", exec_calls, params)
        })
    };
    let deadline = std::time::Instant::now() + Duration::from_secs(15);
    while !held_started.load(Ordering::SeqCst)
        || home.snapshot()["jobs"]
            .as_array()
            .and_then(|jobs| jobs.first())
            .and_then(|j| j["verified"].as_u64())
            != Some(1)
    {
        ensure!(
            std::time::Instant::now() < deadline,
            "frame 10 did not verify and frame 11 did not start in time"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    ensure!(*finished_frames.lock().unwrap() == vec![10]);

    rt.block_on(async {
        task1.abort();
        let _ = task1.await;
        worker1.shutdown().await?;
        Ok::<_, anyhow::Error>(())
    })?;
    drop(worker1);

    // Wait until Home observes the worker disconnected and lists it in `offline`.
    let deadline = std::time::Instant::now() + Duration::from_secs(15);
    loop {
        let roster = home.roster(generation);
        if roster.workers.is_empty() && roster.offline.iter().any(|w| w.id == worker_id) {
            let err = roster
                .resolve("restart-gpu")
                .expect_err("offline worker must not resolve as idle");
            ensure!(
                err.details.as_ref().and_then(|d| d["reason"].as_str()) == Some("worker_offline"),
                "expected worker_offline, got {err:?}"
            );
            break;
        }
        ensure!(
            std::time::Instant::now() < deadline,
            "home did not move disconnected worker to offline roster"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    std::thread::sleep(Duration::from_millis(150));
    ensure!(
        !h1.is_finished(),
        "render.sequence must keep waiting while paired worker restarts"
    );

    // 3. Bring a fresh Worker instance back from the same persisted trust store.
    let (worker2, task2) = spawn_worker(None, &home)?;
    let r1 = h1
        .join()
        .expect("h1 join")
        .expect("render.sequence must resume and finish after worker reconnect");
    ensure!(r1["frame_count"] == 3);
    for f in [10, 11, 12] {
        ensure!(fs::read(out1.join(format!("frame_{f:04}.png")))? == seq_frame_png(f));
    }
    let rendered = finished_frames.lock().unwrap().clone();
    ensure!(
        rendered == vec![10, 11, 12],
        "verified frame 10 must be reused across worker restart, got {rendered:?}"
    );

    // 4. Shut down worker2 again: --no-wait fails immediately with worker_offline,
    //    while a fresh call with default wait=true waits by hostname until worker3 returns.
    rt.block_on(async {
        task2.abort();
        let _ = task2.await;
        worker2.shutdown().await?;
        Ok::<_, anyhow::Error>(())
    })?;
    drop(worker2);
    let deadline = std::time::Instant::now() + Duration::from_secs(15);
    while !home.roster(generation).workers.is_empty() {
        ensure!(
            std::time::Instant::now() < deadline,
            "worker2 did not disconnect"
        );
        std::thread::sleep(Duration::from_millis(10));
    }

    let out_nowait = dir.path().join("seq-offline-nowait");
    let err_off = run_sequence_on_thread(
        rt.handle().clone(),
        home.clone(),
        generation,
        "s-off-nowait",
        local_exec_calls.clone(),
        seq_params("restart-gpu", &[20, 21], &out_nowait, true),
    )
    .expect_err("--no-wait must fail fast on offline paired worker");
    ensure!(
        err_off.details.as_ref().and_then(|d| d["reason"].as_str()) == Some("worker_offline"),
        "expected worker_offline, got {err_off:?}"
    );
    ensure!(fs::read_dir(&out_nowait)?.next().is_none());

    let out2 = dir.path().join("seq-wait-offline");
    let h2 = {
        let handle = rt.handle().clone();
        let home = home.clone();
        let exec_calls = local_exec_calls.clone();
        let params = seq_params("restart-gpu", &[30, 31], &out2, false);
        std::thread::spawn(move || {
            run_sequence_on_thread(handle, home, generation, "s-wait-off", exec_calls, params)
        })
    };
    std::thread::sleep(Duration::from_millis(150));
    ensure!(
        !h2.is_finished(),
        "new render.sequence targeting known offline worker must wait"
    );
    let (worker3, task3) = spawn_worker(None, &home)?;
    let r2 = h2
        .join()
        .expect("h2 join")
        .expect("queued sequence must complete once worker3 reconnects");
    ensure!(r2["frame_count"] == 2);
    for f in [30, 31] {
        ensure!(fs::read(out2.join(format!("frame_{f:04}.png")))? == seq_frame_png(f));
    }

    ensure!(
        local_exec_calls.load(Ordering::SeqCst) == 0,
        "local RenderExecutor must never be invoked (calls={})",
        local_exec_calls.load(Ordering::SeqCst)
    );

    rt.block_on(async {
        task3.abort();
        let _ = task3.await;
        worker3.shutdown().await?;
        server.shutdown().await?;
        Ok::<_, anyhow::Error>(())
    })?;
    Ok(())
}

/// P-RS-3: Strict FIFO admission for concurrent pinned `--worker <W>` orders on
/// Home:
/// - 3 concurrent orders arriving at t0 < t1 < t2 while `<W>` is busy are
///   strictly admitted and completed in order 1 -> 2 -> 3, even when Order 1
///   polls slowly (250 ms) and Orders 2 & 3 poll aggressively (5 ms).
/// - `--no-wait` fails fast with `worker_busy` when a waiter is ahead of it on
///   an otherwise-idle worker.
/// - Mid-sequence `local_priority` preemption preserves Order 1's original
///   head-of-line position ahead of a queued Order 2.
/// - Cancelling/dropping Order 1 while waiting immediately admits Order 2
///   without wedging.
/// - Also exercises 3 concurrent `handle_frame` calls through `prepare_sequence`
///   + `WaitTicket` + `SequenceFarm::dispatch` + `run_with_worker_retry`.
#[test]
fn p_rs_3_pinned_worker_strict_fifo_preemption_and_cancel() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()?;
    let net = Network {
        loopback: true,
        ..Default::default()
    };
    let hold_first = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let first_started = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let release_first = Arc::new(tokio::sync::Notify::new());
    let yield_on_frame = Arc::new(Mutex::new(None));
    let local_busy = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let finished_frames = Arc::new(Mutex::new(Vec::new()));
    let generation = [0x77; 16];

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
                SequenceGatedRenderer {
                    hold_first: hold_first.clone(),
                    first_started: first_started.clone(),
                    release_first: release_first.clone(),
                    yield_on_frame: yield_on_frame.clone(),
                    local_busy: local_busy.clone(),
                    finished_frames: finished_frames.clone(),
                },
            )
            .await?
            .with_hostname("fifo-gpu".into()),
        );
        let ticket = home
            .host(worker.id(), generation, server.address()?)?
            .context("invite")?;
        let session = worker.connect(Some(&ticket.encode())).await?;
        let peer = worker.clone();
        let task = tokio::spawn(async move { peer.serve(session).await });
        tokio::time::timeout(Duration::from_secs(15), async {
            while !home.ready(generation, Device::Cpu) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await?;
        Ok::<_, anyhow::Error>((home, server, worker, task))
    })?;
    let worker_id = worker.id().to_string();

    let make_seq_spec = |session: &str, frames: Vec<i32>| RunSpec {
        worker: Some(worker_id.clone()),
        calibration: Default::default(),
        session: session.into(),
        job: None,
        frames,
        chunk_size: 1,
        recipe: Recipe {
            product: Product::Sequence,
            device: Device::Cpu,
            width: 16,
            height: 16,
            percentage: 100,
            samples: 2,
        },
        extensions: Default::default(),
    };

    let wait_idle = |home: &Home| -> Result<()> {
        let deadline = std::time::Instant::now() + Duration::from_secs(15);
        while !home.ready(generation, Device::Cpu) {
            ensure!(
                std::time::Instant::now() < deadline,
                "worker did not return idle"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
        Ok(())
    };

    // Part A: 3 concurrent multi-frame sequence orders with extreme poll skew
    // (Order 1 polls every 250 ms; Orders 2 & 3 hammer every 5 ms).
    hold_first.store(true, Ordering::SeqCst);
    first_started.store(false, Ordering::SeqCst);
    let mut blocker = home
        .start(
            make_seq_spec("blocker-a", vec![1]),
            generation,
            b"BLENDER-v300".to_vec(),
        )?
        .context("start blocker-a")?;
    let blocker_task = rt.spawn(async move {
        loop {
            match blocker.next().await? {
                Event::Verified { .. } => {}
                Event::Complete => return Ok::<_, anyhow::Error>(()),
                Event::Render { .. } => bail!("unexpected local render"),
            }
        }
    });
    let deadline = std::time::Instant::now() + Duration::from_secs(15);
    while !first_started.load(Ordering::SeqCst) {
        ensure!(
            std::time::Instant::now() < deadline,
            "blocker-a did not start"
        );
        std::thread::sleep(Duration::from_millis(10));
    }

    let (w1, w2, w3) = ([0x01; 16], [0x02; 16], [0x03; 16]);
    ensure!(home.enqueue_waiter(generation, &worker_id, w1) == Some(0));
    ensure!(home.enqueue_waiter(generation, &worker_id, w2) == Some(1));
    ensure!(home.enqueue_waiter(generation, &worker_id, w3) == Some(2));

    let spawn_seq_order =
        |name: &'static str, frames: Vec<i32>, waiter: [u8; 16], poll: Duration| {
            let home = home.clone();
            let wid = worker_id.clone();
            let handle = rt.handle().clone();
            let spec = make_seq_spec(name, frames);
            std::thread::spawn(move || -> Result<()> {
                let deadline = std::time::Instant::now() + Duration::from_secs(20);
                let mut run = loop {
                    ensure!(
                        std::time::Instant::now() < deadline,
                        "{name} timed out waiting"
                    );
                    let _pos = home
                        .enqueue_waiter(generation, &wid, waiter)
                        .context("enqueue")?;
                    // Deliberately attempt `start_as_waiter` unconditionally (even
                    // when `_pos > 0`) to verify Home's atomic FIFO fence prevents
                    // an aggressive poller from jumping ahead of an older waiter.
                    if let Some(r) = home.start_as_waiter(
                        spec.clone(),
                        generation,
                        b"BLENDER-v300".to_vec(),
                        Some(waiter),
                    )? {
                        break r;
                    }
                    std::thread::sleep(poll);
                };
                handle.block_on(async {
                    loop {
                        match run.next().await? {
                            Event::Verified { .. } => {}
                            Event::Complete => return Ok::<_, anyhow::Error>(()),
                            Event::Render { .. } => bail!("unexpected local render"),
                        }
                    }
                })?;
                drop(run);
                home.release_waiter(generation, &wid, waiter);
                Ok(())
            })
        };

    // Start aggressive Order 2 & Order 3 FIRST, and slow Order 1 (250 ms poll).
    let o2 = spawn_seq_order("o2", vec![20, 21], w2, Duration::from_millis(5));
    let o3 = spawn_seq_order("o3", vec![30, 31], w3, Duration::from_millis(5));
    let o1 = spawn_seq_order("o1", vec![10, 11], w1, Duration::from_millis(250));

    release_first.notify_waiters();
    rt.block_on(blocker_task)??;
    o1.join().expect("o1 join")?;
    o2.join().expect("o2 join")?;
    o3.join().expect("o3 join")?;
    ensure!(
        *finished_frames.lock().unwrap() == vec![1, 10, 11, 20, 21, 30, 31],
        "expected strict FIFO [1, 10, 11, 20, 21, 30, 31], got {:?}",
        *finished_frames.lock().unwrap()
    );
    wait_idle(&home)?;

    // Part B: Preemption fairness — Order 1 starts [40, 41], yields on 41 with
    // local_priority while Order 2 [50, 51] is queued behind it; Order 1 must
    // keep head-of-line and finish 41 before Order 2 starts.
    finished_frames.lock().unwrap().clear();
    *yield_on_frame.lock().unwrap() = Some(41);
    let (wp1, wp2) = ([0x11; 16], [0x12; 16]);
    let mut r_p1 = home
        .start_as_waiter(
            make_seq_spec("p1", vec![40, 41]),
            generation,
            b"BLENDER-v300".to_vec(),
            Some(wp1),
        )?
        .context("start p1")?;
    ensure!(home.enqueue_waiter(generation, &worker_id, wp2) == Some(1));
    let p2 = spawn_seq_order("p2", vec![50, 51], wp2, Duration::from_millis(5));

    // Drive p1 until frame 40 verifies and frame 41 yields with local_priority.
    let mut p1_verified = Vec::new();
    let p1_err = rt.block_on(async {
        loop {
            match r_p1.next().await {
                Ok(Event::Verified { unit, .. }) => p1_verified.push(unit.frame),
                Ok(Event::Complete) => return Ok(()),
                Ok(Event::Render { .. }) => panic!("unexpected local render"),
                Err(e) => return Err(e),
            }
        }
    });
    ensure!(
        p1_err.is_err() && p1_verified == vec![40],
        "p1_verified={p1_verified:?}"
    );
    drop(r_p1);

    // Clear local work; wait 200 ms while p2 hammers every 5 ms.
    local_busy.store(false, Ordering::SeqCst);
    wait_idle(&home)?;
    std::thread::sleep(Duration::from_millis(200));
    ensure!(home.enqueue_waiter(generation, &worker_id, wp1) == Some(0));
    // --no-wait (waiter = None) must also fail fast with worker_busy while wp1 is head.
    let probe_spec = make_seq_spec("nowait", vec![99]);
    ensure!(
        home.start(probe_spec.clone(), generation, b"BLENDER-v300".to_vec())?
            .is_none()
    );
    ensure!(home.pinned_worker_transient_reason(generation, &probe_spec) == Some("worker_busy"));

    let p1_retry = spawn_seq_order("p1-retry", vec![41], wp1, Duration::from_millis(10));
    p1_retry.join().expect("p1-retry join")?;
    p2.join().expect("p2 join")?;
    ensure!(
        *finished_frames.lock().unwrap() == vec![40, 41, 50, 51],
        "preempted order must keep head-of-line, got {:?}",
        *finished_frames.lock().unwrap()
    );
    wait_idle(&home)?;

    // Part C: Cancel/drop eviction — releasing head waiter immediately admits Order 2.
    finished_frames.lock().unwrap().clear();
    let (wc1, wc2) = ([0x21; 16], [0x22; 16]);
    ensure!(home.enqueue_waiter(generation, &worker_id, wc1) == Some(0));
    ensure!(home.enqueue_waiter(generation, &worker_id, wc2) == Some(1));
    let r_blocked = home.roster_for(generation, Some(wc2));
    ensure!(r_blocked.workers[0].state == "reserved");
    home.release_waiter(generation, &worker_id, wc1);
    let r_free = home.roster_for(generation, Some(wc2));
    ensure!(r_free.workers[0].state == "idle");
    let c2 = spawn_seq_order("c2", vec![60, 61], wc2, Duration::from_millis(5));
    c2.join().expect("c2 join")?;
    ensure!(*finished_frames.lock().unwrap() == vec![60, 61]);
    wait_idle(&home)?;

    // Part D: 3 concurrent full-handler `handle_frame --worker fifo-gpu` calls
    // (exercising `prepare_sequence` + `WaitTicket` + `SequenceFarm::dispatch`
    // + `run_with_worker_retry` end-to-end; staggered so Order 1 enters a
    // longer backoff than Orders 2 & 3).
    finished_frames.lock().unwrap().clear();
    hold_first.store(true, Ordering::SeqCst);
    first_started.store(false, Ordering::SeqCst);
    let mut blocker_d = home
        .start(
            make_seq_spec("blocker-d", vec![100]),
            generation,
            b"BLENDER-v300".to_vec(),
        )?
        .context("start blocker-d")?;
    let blocker_d_task = rt.spawn(async move {
        loop {
            match blocker_d.next().await? {
                Event::Verified { .. } => {}
                Event::Complete => return Ok::<_, anyhow::Error>(()),
                Event::Render { .. } => bail!("unexpected local render"),
            }
        }
    });
    let deadline = std::time::Instant::now() + Duration::from_secs(15);
    while !first_started.load(Ordering::SeqCst) {
        ensure!(
            std::time::Instant::now() < deadline,
            "blocker-d did not start"
        );
        std::thread::sleep(Duration::from_millis(10));
    }

    let spawn_frame = |frame: i32, name: &'static str| {
        let handle = rt.handle().clone();
        let home = home.clone();
        let out = dir.path().join(format!("fifo-{frame}.png"));
        let params = serde_json::json!({
            "frame": frame,
            "path": out,
            "width": 16,
            "height": 16,
            "samples": 2,
            "engine": "CYCLES",
            "device": "CPU",
            "worker": "fifo-gpu",
            "attach": "none",
            "view": {"location": [0, -5, 2], "target": [0, 0, 0]},
        });
        std::thread::spawn(move || run_frame_on_thread(handle, home, generation, name, params))
    };
    let f1 = spawn_frame(101, "ff1");
    std::thread::sleep(Duration::from_millis(350));
    let f2 = spawn_frame(102, "ff2");
    std::thread::sleep(Duration::from_millis(150));
    let f3 = spawn_frame(103, "ff3");
    std::thread::sleep(Duration::from_millis(100));

    release_first.notify_waiters();
    rt.block_on(blocker_d_task)??;
    f1.join().expect("f1 join").expect("f1 ok");
    f2.join().expect("f2 join").expect("f2 ok");
    f3.join().expect("f3 join").expect("f3 ok");
    ensure!(
        *finished_frames.lock().unwrap() == vec![100, 101, 102, 103],
        "expected strict FIFO [100, 101, 102, 103], got {:?}",
        *finished_frames.lock().unwrap()
    );

    rt.block_on(async {
        serve_task.abort();
        let _ = serve_task.await;
        worker.shutdown().await?;
        server.shutdown().await?;
        Ok::<_, anyhow::Error>(())
    })?;
    Ok(())
}
