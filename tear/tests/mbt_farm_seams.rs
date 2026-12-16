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
            cx.collect(&format!("{step:?}"));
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
