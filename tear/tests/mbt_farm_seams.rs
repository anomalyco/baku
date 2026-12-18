//! M-FARM-5. Merge two causally ordered streams by generated priorities. A
//! crash can span pairing, credit, lease and activation changes, but every
//! history reaches recovery and a verified drain, even during shrinking.
#[path = "support/farm_seams.rs"]
mod seams;

use seams::{Lane, Pair, Take, gpu, worker};
use tear_pbt::prelude::*;

#[derive(Clone, Copy, Debug)]
enum Step {
    Pin,
    Restart,
    Join,
    Revoke,
    Start,
    Claim,
    Pressure,
    Idle,
    Flip,
    Finish,
    Publish,
    Crash,
    Recover,
    Retry,
}

#[tear_pbt::test(profile = "pr")]
fn m_farm_5() {
    use Step::*;
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let cases = r#gen::tuple((r#gen::bytes_len(20), r#gen::bool(), r#gen::bool()));
    property(cases, |cx, (tags, busy, repair)| {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let mut take = Take::new(root, &[None, Some(tags[0]), Some(tags[1])]);
        let mut trust = worker(root);
        let mut pairing = Pair::None;
        #[cfg(unix)]
        let install = seams::install::Install::new(root);
        #[cfg(unix)]
        let running = install.running.clone();
        #[cfg(not(unix))]
        let pending = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        #[cfg(not(unix))]
        let flag = pending.clone();
        cx.collect(if repair { "repair" } else { "new version" });
        let mut lane = Lane::new(root, gpu(tags[2]), move || {
            #[cfg(unix)]
            {
                running.replacement().is_some()
            }
            #[cfg(not(unix))]
            {
                flag.load(std::sync::atomic::Ordering::SeqCst)
            }
        });
        let home = lane.driver.home.clone();
        assert_eq!(trust.id(), lane.worker.id);
        let mut ticket = None;
        let mut job = None;
        let mut claim = None;
        let mut crashed = false;
        let mut staged = 0;
        let mut upgrading = false;
        let mut state = None;
        let mut broker = [
            Pin, Restart, Join, Revoke, Pin, Join, Start, Claim, Pressure, Idle, Claim, Flip,
            Finish, Restart,
        ];
        if !busy {
            broker.swap(11, 12);
        }
        let publication = [Publish, Crash, Recover, Retry, Crash, Recover];
        let (mut a, mut b) = (0, 0);
        for (index, &tag) in tags.iter().enumerate() {
            let step = if usize::from(tag) % (20 - index) < broker.len() - a {
                a += 1;
                broker[a - 1]
            } else {
                b += 1;
                publication[b - 1]
            };
            cx.collect(format!("{step:?}"));
            match step {
                Pin => {
                    ticket = Some(lane.invite());
                    trust.pin(seams::address(home.id())).unwrap();
                    pairing = Pair::Pending;
                }
                Restart => {
                    drop(trust);
                    trust = worker(root);
                }
                Join => {
                    lane.join(&ticket.take().unwrap());
                    trust.paired(home.id()).unwrap();
                    pairing = Pair::Joined;
                    state = Some("idle");
                }
                Revoke => {
                    assert!(home.revoke(&trust.id().to_string()).unwrap());
                    assert!(trust.revoke(&home.id().to_string()).unwrap());
                    assert!(lane.driver.connect(&mut lane.worker, None).is_err());
                    pairing = Pair::None;
                    state = None;
                }
                Start => job = Some(lane.start().unwrap()),
                Claim => {
                    claim = Some(lane.claim());
                    state = Some("rendering");
                }
                Pressure => {
                    let (offer, lease) = claim.take().unwrap();
                    lane.pressure(&offer, &lease);
                    state = Some("yielded");
                }
                Idle => {
                    lane.idle();
                    state = Some("idle");
                }
                Flip => {
                    #[cfg(unix)]
                    {
                        use seams::install::{NEXT, REPAIR};
                        let target = if repair { REPAIR } else { NEXT };
                        install.flip(target);
                        install.check(target, busy);
                    }
                    #[cfg(not(unix))]
                    pending.store(true, std::sync::atomic::Ordering::SeqCst);
                    upgrading = true;
                    assert!(lane.start().is_none());
                }
                Finish => {
                    let (offer, lease) = claim.take().unwrap();
                    rt.block_on(lane.finish(job.take().unwrap(), offer, lease));
                    lane.driver.credit(lane.worker, true).unwrap();
                    state = Some("idle");
                    #[cfg(unix)]
                    if upgrading {
                        use seams::install::{NEXT, REPAIR};
                        install.check(if repair { REPAIR } else { NEXT }, false);
                    }
                }
                Publish => take.commit(tag),
                Retry => {
                    take.cancel(usize::from(tag) % 6);
                    take.commit(staged);
                }
                Crash => {
                    staged = tag;
                    take.stage(tag);
                    take.crash(if b == 2 {
                        usize::from(tag) % 3
                    } else {
                        4 + usize::from(tag) % 2
                    });
                    if b == 5 && tag % 2 == 1 {
                        take.last_rename((tag & 2 != 0).then_some(staged));
                    }
                    crashed = true;
                }
                Recover => {
                    take.recover();
                    crashed = false;
                }
            }
            pairing.check(&trust, home.id());
            assert_eq!(home.upgrade_ready(), upgrading && job.is_none(), "{step:?}");
            if let Some(s) = state {
                lane.check(s);
            }
            if let Some((offer, lease)) = &claim {
                lane.held(offer, lease);
            }
            if !crashed {
                take.check();
            }
        }
        assert_eq!((a, b), (broker.len(), publication.len()));
        assert!(home.upgrade_ready());
    })
    .seed(0x4d46_4152_4d05)
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("M-FARM-5")
    .title("publication replay across pairing, GPU pressure and upgrade drain")
    .check();
}

/// A generated lifecycle crosses both boundaries: restarting the document
/// drops watch/control and restarting the broker reloads the named grant.
#[tear_pbt::test(profile = "pr")]
fn named_render_lifecycle() {
    use ba_farm::{
        home::testing::Driver,
        trust::{Names, Role, Trust},
        watch::Peers,
    };
    use ba_supervisor::farm;
    use seams::farm_fixture::{COHORT, address, peer, sequence};
    property(
        r#gen::tuple((r#gen::bool(), r#gen::bytes_len(4))),
        |cx, (unhost, tags)| {
            let tmp = tempfile::tempdir().unwrap();
            let root = tmp.path();
            let rt = root.join("runtime");
            let state = root.join("state");
            let cfg = root.join("config");
            let file = cfg.join("config.json");
            let names = Names::new(&state, &rt, &cfg, &file);
            let open = || {
                let trust = Trust::fixture(&cfg, Role::Home, [17; 32])
                    .unwrap()
                    .with_names(names.clone())
                    .unwrap();
                let mut d = Driver::new(trust, root.join("runs"), COHORT).unwrap();
                let lookup = names.clone();
                d.home = d
                    .home
                    .with_generation_check(move |name, g| lookup.lookup(name).unwrap() == Some(g));
                d
            };
            let mut driver = open();
            let mut lane = peer(tags[0] % 16, COHORT);
            let doc = farm::grant(&rt, "shot").unwrap();
            let addr = address(driver.home.id());
            let invite = driver
                .home
                .host_named(lane.id, "shot", doc, addr.clone())
                .unwrap()
                .unwrap();
            let grant = names.lookup("shot").unwrap().unwrap();
            assert!(driver.connect(&mut lane, Some(&invite.encode())).unwrap());
            assert!(Peers::home(driver.home.clone()).allowed(lane.id, "shot", Some(doc)));
            assert!(!Peers::home(driver.home.clone()).allowed(lane.id, "other", Some(doc)));
            farm::rotate(&rt, "shot").unwrap();
            drop(driver);
            let mut driver = open();
            assert!(driver.connect_warming(&mut lane, None).unwrap());
            assert_eq!(names.lookup("shot").unwrap(), Some(grant));
            assert!(names.lookup("Shot").unwrap().is_none());
            for foreign in [
                Names::new(&root.join("other"), &rt, &cfg, &file),
                Names::new(&state, &root.join("other"), &cfg, &file),
                Names::new(&state, &rt, &cfg, &cfg.join("other.json")),
            ] {
                assert!(foreign.lookup("shot").unwrap().is_none());
            }
            let new_doc = farm::grant(&rt, "shot").unwrap();
            assert!(!Peers::home(driver.home.clone()).allowed(lane.id, "shot", Some(new_doc)));
            let spec = sequence((1..=6 + i32::from(tags[1] % 20)).collect());
            let mut wrong = spec.clone();
            wrong.session = "other".into();
            assert!(driver.home.start(wrong, grant, vec![1]).unwrap().is_none());
            let mut pinned = spec.clone();
            pinned.worker = Some(lane.id.to_string());
            assert!(!driver.home.can_start(grant, &pinned));
            let run = driver
                .home
                .start(spec, grant, vec![tags[2]; 64])
                .unwrap()
                .unwrap();
            assert!(driver.offer(lane).unwrap().is_none());
            driver.advance(std::time::Duration::from_millis(u64::from(tags[3])));
            driver.credit(lane, true).unwrap();
            let offer = driver.offer(lane).unwrap().unwrap();
            assert!(
                !driver.home.can_start(grant, &sequence(vec![1, 2])),
                "staging is not warmup capacity"
            );
            assert_eq!(driver.fetch(&offer).unwrap(), vec![tags[2]; 64]);
            assert!(driver.take(&offer).unwrap().is_some());
            if unhost {
                cx.collect("unhost");
                assert!(
                    driver
                        .home
                        .host_named(lane.id, "other", farm::grant(&rt, "other").unwrap(), addr)
                        .unwrap()
                        .is_none()
                );
                assert!(driver.home.unhost(lane.id, "shot").unwrap());
                assert!(Peers::home(driver.home.clone()).admitted(lane.id));
                assert!(names.lookup("other").unwrap().is_some());
            } else {
                cx.collect("revoke");
                assert!(driver.home.revoke(&lane.id.to_string()).unwrap());
            }
            assert!(driver.fetch(&offer).is_err());
            assert!(names.lookup("shot").unwrap().is_none());
            drop(run);
            drop(driver);
            let mut reopened = open();
            assert_eq!(reopened.connect(&mut lane, None).is_ok(), unhost);
            assert!(!reopened.home.ready(grant, COHORT.device));
        },
    )
    .seed(0x4d46_4152_4d06)
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("M-FARM-6")
    .title("named render grant and worker credit across restart, unhost and revoke")
    .check();
}

// A subprocess keeps environment selection independent of parallel trials.
#[test]
fn slot_child() {
    use ba_supervisor::gpu_slot::{SlotRequest, acquire};
    let Some(expected) = std::env::var_os("TEAR_EXPECT_SLOT") else {
        return;
    };
    let prefix = ba_supervisor::default_gpu_slot_prefix();
    assert_eq!(prefix, std::path::PathBuf::from(expected).join("gpu-slot"));
    let slot = acquire(
        &SlotRequest::new(1, 0, &prefix),
        &mut || None,
        || false,
        |_| {},
    )
    .unwrap();
    assert_eq!(slot.slot.path, prefix.with_file_name("gpu-slot-1.lock"));
    assert!(slot.slot.path.is_file());
}

#[tear_pbt::test(profile = "pr")]
fn runtime_state_slot_lifecycle() {
    property(r#gen::bytes_len(3), |_, order| {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().canonicalize().unwrap();
        let rt = root.join("rt");
        let state = root.join("state");
        let mut domains = [
            (order[0], true, true, rt.clone()),
            (order[1], false, true, state.join("runtime")),
            (order[2], true, false, rt.clone()),
        ];
        domains.sort_by_key(|x| x.0);
        for (_, runtime, persistent, expected) in domains {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.args(["--exact", "slot_child"])
                .env("TEAR_EXPECT_SLOT", expected)
                .env_remove("BAKU_RUNTIME_DIR")
                .env_remove("BAKU_STATE_DIR")
                .env("XDG_CONFIG_HOME", root.join("config"));
            if runtime {
                cmd.env("BAKU_RUNTIME_DIR", &rt);
            }
            if persistent {
                cmd.env("BAKU_STATE_DIR", &state);
            }
            let out = cmd.output().unwrap();
            assert!(
                out.status.success(),
                "{}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    })
    .seed(0x4d46_4152_4d07)
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("M-FARM-7")
    .title("slot admission follows runtime and state overrides across process restarts")
    .check();
}
