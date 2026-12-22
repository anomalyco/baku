//! P-FARM-10..14. Case budgets, not wall time: fsync, subprocess startup and
//! exact Blender saves all depend on the machine. Keep shrinking and replay.
#[path = "support/farm_preflight.rs"]
mod preflight;
#[path = "support/farm_seams.rs"]
mod seams;

use ba_farm::trust::{Role, Trust};
use seams::{Lane, Pair, Take, address, gpu, worker};
use std::fs;
#[cfg(unix)]
use std::path::Path;
use tear_pbt::prelude::*;

#[tear_pbt::test(profile = "pr")]
fn p_farm_10_publication() {
    let cases = r#gen::tuple((
        r#gen::vec(r#gen::option(r#gen::u8_range(0..=127)), 2..=7),
        r#gen::bytes_len(4),
    ));
    property(cases, |cx, (previous, tags)| {
        let dir = tempfile::tempdir().unwrap();
        let mut take = Take::new(dir.path(), &previous);
        let n = previous.len();
        take.stage(tags[0] | 128);
        let stop = usize::from(tags[1]) % (2 * n);
        cx.collect(if stop < n {
            "staging"
        } else if stop == n {
            "intent"
        } else {
            "partial rename"
        });
        take.crash(stop);
        if stop == 2 * n - 1 {
            take.last_rename((tags[3] & 1 == 1).then_some(tags[0] | 128));
        }
        take.recover();
        take.commit(tags[0] | 128);
        // A later interrupted replacement must preserve the *last* commit.
        take.stage(tags[2] & 127);
        take.cancel(usize::from(tags[3]) % (2 * n));
        take.commit(tags[2] & 127);
    })
    .seed(0x4641_524d_0010)
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-FARM-10")
    .title("crash rollback and retry publish one byte-exact take")
    .check();
}

#[cfg(unix)]
#[tear_pbt::test(profile = "pr")]
fn p_farm_11_generations() {
    use seams::install::{Install, NEXT, OLD, REPAIR};
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let cases = r#gen::tuple((
        r#gen::constant_from(vec![OLD, NEXT, REPAIR]),
        r#gen::bool(),
        r#gen::vec(r#gen::constant_from(vec![OLD, NEXT, REPAIR]), 2..=10),
    ));
    property(cases, |cx, (target, busy, flips)| {
        cx.collect(target);
        let dir = tempfile::tempdir().unwrap();
        let install = Install::new(dir.path());
        // A read racing atomic activation may see either sibling, never an
        // arbitrary path. Assert exact detection again after the writer stops.
        std::thread::scope(|s| {
            s.spawn(|| {
                for &generation in &flips {
                    install.flip(generation);
                }
            });
            for _ in 0..flips.len() * 2 {
                if let Some(exe) = install.running.replacement() {
                    assert!([NEXT, REPAIR].iter().any(|name| {
                        exe == dir
                            .path()
                            .canonicalize()
                            .unwrap()
                            .join("versions")
                            .join(name)
                            .join("bin/ba-daemon")
                    }));
                }
            }
        });
        install.flip(OLD);
        install.check(OLD, false);
        let running = install.running.clone();
        let mut lane = Lane::new(dir.path(), ba_farm::Device::Cpu, move || {
            running.replacement().is_some()
        });
        lane.join(&lane.invite());
        let active = busy.then(|| (lane.start().unwrap(), lane.claim()));
        install.flip(target);
        install.check(target, busy);
        let changed = target != OLD;
        assert_eq!(lane.driver.home.upgrade_ready(), changed && !busy);
        if let Some((run, (offer, lease))) = active {
            lane.held(&offer, &lease);
            rt.block_on(lane.finish(run, offer, lease));
            lane.driver.credit(lane.worker, true).unwrap();
        }
        assert_eq!(lane.driver.home.upgrade_ready(), changed);
        assert_eq!(lane.start().is_none(), changed);
        install.check(target, false);
    })
    .seed(0x4641_524d_0011)
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-FARM-11")
    .title("generation switches defer handover until verified leases finish")
    .check();
}

#[cfg(unix)]
fn headless(root: &Path, tags: &[u8]) {
    use std::os::unix::fs::{PermissionsExt, symlink};
    let dir = root.join("headless");
    let open = || Trust::open(&dir, Role::Worker);
    let id = open().unwrap().id();
    let path = dir.join("identity.key");
    let valid = fs::read(&path).unwrap();
    assert_eq!(
        fs::metadata(&path).unwrap().permissions().mode() & 0o777,
        0o600
    );
    for &tag in tags {
        assert_eq!(open().unwrap().id(), id);
        match tag % 3 {
            0 => {
                let mut corrupt = valid.clone();
                corrupt[tag as usize % valid.len()] ^= 1 << (tag % 8);
                fs::write(&path, corrupt).unwrap();
                assert!(open().is_err());
                fs::write(&path, &valid).unwrap();
            }
            1 => {
                // The Unix reader requires owner-only access; the writer creates 0600.
                fs::set_permissions(
                    &path,
                    fs::Permissions::from_mode(0o600 | (1 << (tag / 3 % 6))),
                )
                .unwrap();
                assert!(open().is_err());
                fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
            }
            _ => {
                let saved = dir.join("saved");
                fs::rename(&path, &saved).unwrap();
                symlink(&saved, &path).unwrap();
                assert!(open().is_err());
                fs::remove_file(&path).unwrap();
                fs::rename(saved, &path).unwrap();
            }
        }
    }
    assert_eq!(open().unwrap().id(), id);
    assert_eq!(fs::read(path).unwrap(), valid);
}

#[tear_pbt::test(profile = "pr")]
fn p_farm_13_join_and_identity() {
    property(r#gen::vec(r#gen::u8_range(0..=255), 4..=16), |cx, tags| {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let open = || Trust::fixture(&root.join("host"), Role::Home, [9; 32]).unwrap();
        let mut home = open();
        let mut w = worker(root);
        let id = home.id();
        let peer = w.id();
        let ticket = home.host(peer, [1; 16], address(id)).unwrap().unwrap();
        assert!(!ticket.expired_at(ticket.expires_at - 1));
        assert!(ticket.expired_at(ticket.expires_at));
        drop(home);
        // Restart prunes *all* old invitations, including expired records.
        let store = root.join("host/workers.json");
        let mut saved: serde_json::Value =
            serde_json::from_slice(&fs::read(&store).unwrap()).unwrap();
        saved["invites"][0]["expires_at"] = (1 + u64::from(tags[0])).into();
        fs::write(&store, serde_json::to_vec(&saved).unwrap()).unwrap();
        home = open();
        assert!(!home.pending(peer));
        assert!(home.redeem(peer, ticket.id, ticket.token).is_err());
        let pruned: serde_json::Value = serde_json::from_slice(&fs::read(store).unwrap()).unwrap();
        assert_eq!(pruned["invites"], serde_json::json!([]));

        let mut model = Pair::None;
        for op in [0, 1, 2, 3, 0, 2]
            .into_iter()
            .chain(tags.iter().map(|t| t % 4))
        {
            match op {
                0 => {
                    w.pin(address(id)).unwrap();
                    if model != Pair::Joined {
                        model = Pair::Pending;
                    }
                }
                1 => {
                    drop(w);
                    w = worker(root);
                }
                2 => {
                    if model == Pair::Pending {
                        let ticket = home.host(peer, [1; 16], address(id)).unwrap().unwrap();
                        home.redeem(peer, ticket.id, ticket.token).unwrap();
                    }
                    assert_eq!(w.paired(id).is_ok(), model != Pair::None);
                    if model != Pair::None {
                        model = Pair::Joined;
                    }
                }
                _ => {
                    assert_eq!(w.revoke(&id.to_string()).unwrap(), model != Pair::None);
                    assert_eq!(
                        home.revoke(&peer.to_string()).unwrap(),
                        model == Pair::Joined
                    );
                    model = Pair::None;
                }
            }
            cx.collect(format!("{model:?}"));
            model.check(&w, id);
            assert_eq!(home.allowed(peer, [1; 16]), model == Pair::Joined);
        }
        #[cfg(unix)]
        headless(root, &tags);
    })
    .seed(0x4641_524d_0013)
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-FARM-13")
    .title("pinned is not paired; private identities survive restarts and reject tampering")
    .check();
}

#[tear_pbt::test(profile = "pr")]
fn p_farm_14_local_priority() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    property(
        r#gen::tuple((r#gen::u8_range(0..=4), r#gen::usize_range(1..=5))),
        |cx, (tag, rounds)| {
            let root = tempfile::tempdir().unwrap();
            let mut lane = Lane::new(root.path(), gpu(tag), || false);
            cx.collect(lane.device.backend());
            rt.block_on(probe::check(root.path(), lane.device)).unwrap();
            lane.join(&lane.invite());
            let mut run = lane.start().unwrap();
            for _ in 0..rounds {
                let (offer, lease) = lane.claim_with(&rt, &mut run);
                lane.pressure(&offer, &lease);
                lane.idle();
            }
            let (offer, lease) = lane.claim_with(&rt, &mut run);
            rt.block_on(lane.finish(run, offer, lease));
        },
    )
    .seed(0x4641_524d_0014)
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-FARM-14")
    .title("local priority fences the old attempt without demoting the GPU")
    .check();
}

// P-FARM-14's other end: drive Worker::pull over a private loopback connection.
// Hold the second warmup at a rendezvous, so even an immediate retry cannot
// race the yielded observation. Only an actual backend failure permits fallback.
mod probe {
    use super::*;
    use ba_farm::{
        CancellationToken, Recipe, Unit,
        broker::{Cohort, Home},
        endpoint::Network,
        wire::Reason,
        worker::{Renderer, Worker},
    };
    use std::{
        sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        },
        time::Duration,
    };
    use tokio::sync::Notify;

    struct Busy {
        first: AtomicBool,
        blocked: Arc<Notify>,
        resume: Arc<Notify>,
    }

    impl Renderer for Busy {
        fn busy(&self) -> bool {
            false
        }

        async fn warmup(&self) -> Result<(), Reason> {
            if self.first.swap(false, Ordering::Relaxed) {
                return Err(Reason::LocalPriority);
            }
            self.blocked.notify_one();
            self.resume.notified().await;
            Ok(())
        }

        async fn render(
            &self,
            _: Arc<tempfile::TempPath>,
            _: Recipe,
            _: Unit,
            _: CancellationToken,
        ) -> Result<Vec<u8>, Reason> {
            unreachable!("no scene submitted")
        }
    }

    pub async fn check(root: &std::path::Path, device: ba_farm::Device) -> anyhow::Result<()> {
        let cohort = Cohort {
            device,
            abi: [4; 32],
            profile: [5; 32],
        };
        let net = Network {
            loopback: true,
            ..Default::default()
        };
        let home = Home::new(
            Trust::fixture(&root.join("server"), Role::Home, [18; 32])?,
            root.join("runs"),
            vec![cohort],
        )?;
        let server = home.listen(net).await?;
        let blocked = Arc::new(Notify::new());
        let resume = Arc::new(Notify::new());
        let renderer = Busy {
            first: AtomicBool::new(true),
            blocked: blocked.clone(),
            resume: resume.clone(),
        };
        let w = Worker::bind(worker(root), net, root.join("cache"), cohort, renderer)
            .await?
            .with_probe_retry(true);
        let ticket = home.host(w.id(), [7; 16], server.address()?)?.unwrap();
        let session = w.connect(Some(&ticket.encode())).await?;
        let observe = async {
            blocked.notified().await;
            let yielded = &w.snapshot()["workers"][0];
            assert_eq!(yielded["state"], "yielded");
            assert_eq!(yielded["reason"], "local_priority");
            assert_eq!(yielded["cycles"], device.backend());
            assert!(!w.probe_failed());
            resume.notify_one();
            while !home.ready([7; 16], device) {
                tokio::task::yield_now().await;
            }
            let idle = &w.snapshot()["workers"][0];
            assert_eq!(idle["state"], "idle");
            assert_eq!(idle["cycles"], device.backend());
            assert!(!w.probe_failed());
        };
        tokio::select! {
            result = w.serve(session) => panic!("probe ended the connection: {result:?}"),
            result = tokio::time::timeout(Duration::from_secs(10),observe) => result?,
        }
        w.shutdown().await?;
        server.shutdown().await
    }
}
