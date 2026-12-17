//! P-FARM-4..5 use the real grant database, invitation codec and supervisor's
//! park/wake transaction. The key source is a fixture, never a login store.
//! No ticket, signature or token is part of a generated case or a diagnostic.
use super::farm_fixture::{COHORT, address, peer, sequence};
use ba_farm::{
    Id,
    home::testing::Driver,
    invite::Invite,
    iroh::EndpointId,
    trust::{Role, Trust},
};
use ba_protocol::BaConfig;
use ba_supervisor::{farm, parking};
use std::{fs, path::Path};
use tear_pbt::prelude::*;

fn open(root: &Path) -> Trust {
    let root = root.to_owned();
    Trust::fixture(&root.join("trust"), Role::Home, [17; 32])
        .unwrap()
        .with_current_generations(move |ids| farm::current_generations(&root, ids))
}

fn invite(home: &mut Trust, worker: EndpointId, generation: Id) -> Invite {
    home.host(worker, generation, address(home.id()))
        .unwrap()
        .expect("fresh invitation")
}

fn authorized(home: &Trust, root: &Path, name: &str, id: EndpointId) -> bool {
    farm::generation(root, name)
        .unwrap()
        .is_some_and(|g| home.allowed(id, g))
}

#[test]
fn recycled_session_does_not_consume_live_grant_capacity() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let mut home = open(root);
    let worker = peer(1, COHORT).id;
    let addr = address(home.id());
    // A still-current pre-boot grant must survive another name's churn.
    let keep = farm::grant(root, "keep").unwrap();
    let ticket = invite(&mut home, worker, keep);
    home.redeem(worker, ticket.id, ticket.token).unwrap();
    let mut retired = Vec::new();
    for _ in 0..65 {
        let current = farm::grant(root, "shot").unwrap();
        assert!(
            home.host(worker, current, addr.clone())
                .expect("retired generations filled the grant table")
                .is_none()
        );
        assert!(home.allowed(worker, current));
        farm::rotate(root, "shot").unwrap();
        retired.push(current);
    }
    // A different name should also reclaim the last destroyed generation.
    for n in 1..64 {
        let next = farm::grant(root, &format!("live-{n}")).unwrap();
        assert!(home.host(worker, next, addr.clone()).unwrap().is_none());
    }
    let overflow = farm::grant(root, "overflow").unwrap();
    assert!(
        home.host(worker, overflow, addr).is_err(),
        "must not evict a live grant"
    );
    drop(home);
    let home = open(root);
    assert!(home.allowed(worker, keep));
    assert!(retired.iter().all(|&id| !home.allowed(worker, id)));
    assert!(!home.allowed(worker, overflow));
}

#[tear_pbt::test(profile = "pr")]
fn p_farm_4_signed_grants_generations_and_revocation() {
    let cases = r#gen::tuple((
        r#gen::alphanumeric().min_len(1).max_len(24),
        r#gen::u8_range(1..=80),
        r#gen::u8_range(1..=3),
    ));
    property(cases, |cx, (name, tag, extra)| {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let session = &format!("shot-{name}");
        let mut home = open(root);
        let mut worker =
            Trust::fixture(&root.join("worker"), Role::Worker, [tag + 100; 32]).unwrap();
        let id = worker.id();
        let other = peer(tag + 1, COHORT).id;
        let generation = farm::grant(root, session).unwrap();
        assert_eq!(farm::grant(root, session).unwrap(), generation);
        let ticket = invite(&mut home, id, generation);
        assert!(home.pending(id) && !home.admitted(id));
        assert!(!authorized(&home, root, session, id));
        assert_eq!(ticket.addr.id, home.id());
        let received = Invite::decode(&ticket.encode(), id).unwrap();
        worker.pin(received.addr.clone()).unwrap();
        assert!(home.redeem(other, received.id, received.token).is_err());
        let mut changed = received.id;
        changed[usize::from(tag) % 16] ^= 1;
        assert!(home.redeem(id, changed, received.token).is_err());
        let mut bad = received.token;
        bad[usize::from(tag) % 32] ^= 1;
        assert!(home.redeem(id, received.id, bad).is_err());
        home.redeem(id, received.id, received.token).unwrap();
        worker.paired(home.id()).unwrap();
        assert_eq!(worker.home().unwrap().id, home.id());
        assert!(home.redeem(id, received.id, received.token).is_err());
        assert!(authorized(&home, root, session, id));
        assert!(!authorized(&home, root, session, other));

        let mut grants = vec![generation];
        for n in 0..extra {
            let g = farm::grant(root, &format!("other-{n}")).unwrap();
            assert!(!home.allowed(id, g), "P-FARM-4: implicit session grant");
            assert!(home.host(id, g, address(home.id())).unwrap().is_none());
            grants.push(g);
        }
        // The checkpoint's own version is not a new logical document.
        // Exercise publication, verified restoration and consumption.
        let data = generation.to_vec();
        parking::commit(root, session, &BaConfig::default(), true, |staging| {
            fs::write(staging.join("document"), &data).map_err(|e| e.to_string())?;
            Ok(serde_json::json!({"session":session}))
        })
        .unwrap();
        assert!(parking::is_parked(root, session).unwrap());
        assert!(authorized(&home, root, session, id));
        drop(home);
        let mut home = open(root);
        let (checkpoint, _) = parking::parked(root, session).unwrap().unwrap();
        assert_eq!(fs::read(checkpoint.join("document")).unwrap(), data);
        parking::resumed(root, session).unwrap();
        assert!(!parking::is_parked(root, session).unwrap());
        assert_eq!(farm::generation(root, session).unwrap(), Some(generation));
        assert!(grants.iter().all(|g| home.allowed(id, *g)));
        assert!(home.redeem(id, received.id, received.token).is_err());

        // Keep an authenticated offer open across destruction. Neither
        // the next fetch nor the next claim may use the old generation,
        // even though the durable peer grant still names it.
        let mut driver = Driver::new(home, root.join("journal"), COHORT).unwrap();
        let runtime = root.to_owned();
        driver.home = driver.home.with_generation_check(move |name, g| {
            matches!(farm::generation(&runtime,name), Ok(Some(current)) if current == g)
        });
        let mut lane = peer(tag, COHORT);
        assert_eq!(lane.id, id);
        assert!(driver.connect(&mut lane, None).unwrap());
        let mut spec = sequence(vec![-2, 0, 2, 4]);
        spec.session = session.clone();
        let run = driver
            .home
            .start(spec.clone(), generation, data.clone())
            .unwrap()
            .unwrap();
        let offer = driver.offer(lane).unwrap().unwrap();
        assert_eq!(driver.fetch(&offer).unwrap(), data);
        farm::rotate(root, session).unwrap();
        assert!(driver.fetch(&offer).is_err());
        assert!(driver.take(&offer).is_err());
        let fresh = farm::grant(root, session).unwrap();
        assert!(driver.fetch(&offer).is_err() && driver.take(&offer).is_err());
        driver.credit(lane, true).unwrap();
        assert!(driver.home.start(spec, fresh, data).unwrap().is_none());
        drop(run);
        drop(driver);
        let mut home = open(root);
        assert!(!grants.contains(&fresh));
        assert!(
            !authorized(&home, root, session, id),
            "P-FARM-4: name reuse leaked a grant"
        );
        assert!(home.host(id, fresh, address(home.id())).unwrap().is_none());
        assert!(authorized(&home, root, session, id));
        let key = id.to_string();
        assert!(home.revoke(&key).unwrap());
        assert!(!home.admitted(id) && !home.pending(id));
        assert!(!home.allowed(id, fresh) && grants.iter().all(|g| !home.allowed(id, *g)));
        let epoch = home.epoch();
        assert!(!home.revoke(&key).unwrap());
        assert_eq!(home.epoch(), epoch);
        assert!(worker.revoke(&home.id().to_string()).unwrap());
        assert!(worker.home().is_none());
        drop(home);
        let mut home = open(root);
        assert!(!home.admitted(id) && !home.allowed(id, fresh));
        let pending = invite(&mut home, id, fresh);
        assert!(home.revoke(&key).unwrap() && !home.revoke(&key).unwrap());
        assert!(home.redeem(id, pending.id, pending.token).is_err());
        let replacement = invite(&mut home, id, fresh);
        home.redeem(id, replacement.id, replacement.token).unwrap();
        assert!(home.allowed(id, fresh));
        assert!(grants.iter().all(|g| !home.allowed(id, *g)));
        cx.collect(if extra == 1 {
            "two grants"
        } else {
            "many grants"
        });
    })
    .seed(0x4641_524d_0004)
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-FARM-4")
    .title("park/wake preserves grants, recreate and revoke fence them durably")
    .check();
}

#[tear_pbt::test(profile = "pr")]
fn p_farm_5_ticket_legal_and_malformed_inputs() {
    let cases = r#gen::tuple((
        r#gen::u8_range(0..=80),
        r#gen::usize_range(0..=8192),
        r#gen::u8_range(0..=3),
    ));
    property(cases, |cx, (tag, index, damage)| {
        let root = tempfile::tempdir().unwrap();
        let mut home = open(root.path());
        let id = peer(tag, COHORT).id;
        let wrong = peer(tag + 1, COHORT).id;
        let ticket = invite(&mut home, id, [tag; 16]);
        let text = ticket.encode();
        assert!(Invite::decode(&text, wrong).is_err());
        assert!(Invite::decode(&text, home.id()).is_err());
        let mut changed = text.clone();
        let at = index % changed.len();
        match damage {
            0 => {
                cx.collect("truncated");
                changed.truncate(at);
            }
            1 => {
                cx.collect("changed");
                let replacement = if changed.as_bytes()[at] == b'a' {
                    "b"
                } else {
                    "a"
                };
                changed.replace_range(at..=at, replacement);
            }
            2 => {
                cx.collect("extra suffix");
                changed.push('!');
            }
            _ => {
                cx.collect("extra prefix");
                changed.insert(0, '!');
            }
        }
        assert!(
            Invite::decode(&changed, id).is_err(),
            "P-FARM-5: malformed ticket"
        );
        let decoded = Invite::decode(&format!(" \n{text}\t "), id).unwrap();
        assert!(decoded == ticket);
        assert!(home.redeem(wrong, decoded.id, decoded.token).is_err());
        home.redeem(id, decoded.id, decoded.token).unwrap();
        assert!(home.redeem(id, decoded.id, decoded.token).is_err());
    })
    .seed(0x4641_524d_0005)
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-FARM-5")
    .title("a signed invitation admits exactly the named identity once")
    .check();
}

#[tear_pbt::test(profile = "pr")]
fn p_farm_16_direct_worker_selection() {
    let cases = r#gen::tuple((
        r#gen::u8_range(1..=80),
        r#gen::usize_range(8..=64),
        r#gen::bool(),
    ));
    property(cases, |_, (tag, len, revoke)| {
        let dir = tempfile::tempdir().unwrap();
        let mut driver = super::farm_fixture::broker(dir.path());
        let generation = super::farm_fixture::GENERATION;
        let mut a = peer(tag, COHORT);
        let mut b = peer(tag + 1, COHORT);
        let id = a.id.to_string();
        let prefix = id[..len].to_ascii_uppercase();
        for lane in [&mut a, &mut b] {
            let ticket = driver
                .home
                .host(lane.id, generation, address(driver.home.id()))
                .unwrap()
                .unwrap();
            assert!(driver.connect(lane, Some(&ticket.encode())).unwrap());
        }
        let roster = driver.home.roster(generation);
        for name in ["hOmE", "LOCAL"] {
            assert!(roster.resolve(name).unwrap().is_none());
        }
        for name in ["", "unknown", "FiXtUrE", "linux", &id[..7]] {
            assert!(roster.resolve(name).is_err());
        }
        assert_eq!(roster.resolve(&prefix).unwrap().unwrap().id, id);
        assert!(driver.home.roster([0; 16]).resolve(&prefix).is_err());
        let mut collision = roster;
        let same = collision.workers[0].id[..8].to_owned();
        collision.workers[1].id.replace_range(..8, &same);
        assert!(collision.resolve(&collision.workers[0].id[..8]).is_err());
        let mut run = sequence(vec![1]);
        run.worker = Some(id.clone());
        let active = driver
            .home
            .start(run.clone(), generation, vec![42; 128])
            .unwrap()
            .unwrap();
        assert!(driver.offer(b).unwrap().is_none());
        let offer = driver.offer(a).unwrap().unwrap();
        assert_eq!(driver.fetch(&offer).unwrap(), vec![42; 128]);
        assert_eq!(driver.take(&offer).unwrap().unwrap().units.len(), 1);
        if revoke {
            assert!(driver.home.revoke(&id).unwrap());
        } else {
            driver.disconnect(a);
        }
        assert!(driver.fetch(&offer).is_err());
        assert!(driver.offer(b).unwrap().is_none());
        drop(active);
        let remaining = driver.home.roster(generation);
        assert!(remaining.resolve(&prefix).is_err());
        assert_eq!(
            remaining.resolve("FiXtUrE").unwrap().unwrap().id,
            b.id.to_string()
        );
        assert_eq!(
            remaining.resolve("LINUX").unwrap().unwrap().id,
            b.id.to_string()
        );
        assert!(
            driver
                .home
                .start(run, generation, vec![42; 128])
                .unwrap()
                .is_none()
        );
    })
    .seed(0x4641_524d_0016)
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-FARM-16")
    .title("direct selection resolves one live grant and cannot fail over")
    .check();
}
