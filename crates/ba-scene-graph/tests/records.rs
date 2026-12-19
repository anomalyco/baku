mod common;
use ba_scene_graph::{lease::*, *};
use common::*;

#[test]
fn instance_motion_attributes_assets_and_remap() {
    let mut s = fixture();
    let mut samples = Vec::new();
    for x in [-1., 0., 1.] {
        let mut m = IDENTITY;
        m[3] = x;
        samples.extend(m.into_iter().flat_map(f32::to_le_bytes));
    }
    let values = s.resources.raw(10, samples).unwrap();
    let times = s
        .resources
        .raw(
            5,
            [-1., 0., 1.]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        )
        .unwrap();
    let motion = s
        .resources
        .motion(&Motion {
            n: 3,
            mode: 1,
            open: -1.,
            close: 1.,
            times,
            values,
        })
        .unwrap();
    let name = s.resources.string("mask").unwrap();
    let data = s.resources.raw(5, 1f32.to_le_bytes().to_vec()).unwrap();
    let attrs = s
        .resources
        .attributes(&mut [Attribute {
            name,
            domain: 9,
            format: 5,
            semantic: 0,
            flags: 0,
            count: 1,
            data,
        }])
        .unwrap();
    let cube = s.entities.get_mut(&id(1)).unwrap();
    cube.attrs = attrs;
    cube.motion = motion;
    s.assets.0.insert(id(123), vec![1, 2, 3, 4]);
    let scene = s.build().unwrap();
    let epoch = Epoch::default();
    for align in [Alignment::Cpu, Alignment::Metal, Alignment::Windows] {
        let guard = epoch.lease(&scene, align).unwrap();
        let reader = guard.map().unwrap();
        assert_eq!(reader.entity(id(1)), scene.entity(id(1)));
        assert_eq!(reader.asset(id(123)).unwrap(), &[1, 2, 3, 4]);
        let mesh = reader.mesh_view(id(1)).unwrap();
        assert_eq!(mesh.position(0), Some([-1., -1., -1.]));
        assert_eq!(mesh.triangle(0), Some([0, 2, 1]));
        assert_eq!(mesh.triangle(12), None);
        assert_eq!(
            reader
                .camera(reader.render_settings().camera)
                .unwrap()
                .lens_mm,
            50.
        );
        assert_eq!(reader.light(id(4)).unwrap().energy, 50.);
        assert_eq!(reader.bytes(data).unwrap(), 1f32.to_le_bytes());
        let mut ticket = guard.ticket().clone();
        ticket.entries[0].allocation_len = u64::MAX;
        assert!(ReadLease::map(guard.region(), &ticket, guard.descriptor(), align).is_err());
    }
    assert_eq!(epoch.live_regions(), 0);
}

#[test]
fn invalid_edit_is_atomic() {
    let store = SceneStore::new(fixture().build().unwrap());
    let old = store.head();
    let mut e = old.entity(id(1)).unwrap();
    e.transform[0] = f32::NAN;
    for op in [SceneOp::from(e), SceneOp::Delete(id(3))] {
        assert!(
            store
                .commit(CommitRequest {
                    base_revision: 0,
                    actor_id: "ui".into(),
                    ops: vec![op]
                })
                .is_err()
        );
        assert_eq!(store.head().root(), old.root());
    }
}

#[test]
fn same_id_batch_and_checkout_aba() {
    let store = SceneStore::new(fixture().build().unwrap());
    let initial = store.head();
    let old = initial.entity(id(1)).unwrap();
    let mut changed = old.clone();
    changed.visibility = 1;
    let commit = |ops| {
        store.commit(CommitRequest {
            base_revision: 0,
            actor_id: "agent".into(),
            ops,
        })
    };
    assert!(commit(vec![changed.clone().into(), SceneOp::Delete(old.id)]).is_err());
    assert_eq!(store.head().root(), initial.root());
    commit(vec![changed.into()]).unwrap();
    store.checkout_revision(0).unwrap();
    let stale = commit(vec![old.clone().into()]).unwrap_err();
    assert_eq!(stale.conflicting_entities, vec![old.id]);
    let before = store.head();
    store.checkout_revision(1).unwrap();
    store.checkout_revision(0).unwrap();
    let err = store
        .commit(CommitRequest {
            base_revision: before.revision(),
            actor_id: "qa".into(),
            ops: vec![old.clone().into()],
        })
        .unwrap_err();
    assert_eq!(err.conflicting_entities, vec![old.id]);
}

#[test]
fn killed_writer_cannot_publish_a_partial_region() {
    use std::io::{BufRead, BufReader, Write};
    use std::process::{Command, Stdio};
    if std::env::var_os("BSG_TEST_WRITER").is_some() {
        let _ = Region::create(65536, |b| {
            b[..32].fill(17);
            println!("PARTIAL");
            std::io::stdout().flush().unwrap();
            std::thread::park();
        });
        panic!("interrupted producer returned");
    }
    let epoch = Epoch::default();
    let initial = fixture().build().unwrap();
    let guard = epoch.lease(&initial, Alignment::Cpu).unwrap();
    epoch.publish(guard.map().unwrap());
    let mut writer = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "killed_writer_cannot_publish_a_partial_region",
            "--nocapture",
        ])
        .env("BSG_TEST_WRITER", "1")
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    assert!(
        BufReader::new(writer.stdout.take().unwrap())
            .lines()
            .any(|l| l.unwrap().contains("PARTIAL"))
    );
    writer.kill().unwrap();
    assert!(!writer.wait().unwrap().success());
    assert_eq!(epoch.pin().unwrap().root(), initial.root());
    drop(guard);
    epoch.retire();
    assert_eq!((epoch.live_leases(), epoch.live_regions()), (0, 0));
}

#[test]
fn late_reader_cannot_roll_back_publication() {
    let epoch = Epoch::default();
    let store = SceneStore::new(fixture().build().unwrap());
    let late = epoch
        .lease(&store.head(), Alignment::Cpu)
        .unwrap()
        .map()
        .unwrap();
    let mut e = store.head().entity(id(2)).unwrap();
    e.transform[3] = 12.;
    store
        .commit(CommitRequest {
            base_revision: 0,
            actor_id: "ui".into(),
            ops: vec![e.into()],
        })
        .unwrap();
    let newer = epoch.lease(&store.head(), Alignment::Cpu).unwrap();
    assert!(epoch.publish(newer.map().unwrap()));
    assert!(!epoch.publish(late));
    assert_eq!(epoch.pin().unwrap().revision(), 1);
    epoch.retire();
    assert_eq!(epoch.live_regions(), 1);
    drop(newer);
    assert_eq!(epoch.live_regions(), 0);
}

// Cross-toolchain canary: fail on accidental changes to schema, fixture or
// encodings even when encoder and validator drift together on one platform.
#[test]
fn portable_fixture() {
    let scene = fixture().build().unwrap();
    let descriptor = scene.descriptor();
    let digest = blake3::hash(&descriptor);
    assert_eq!(
        digest.to_hex().as_str(),
        "e6a8326773e029de89cbda64e973915df7bc147c8e04b618d1728123f433c6eb"
    );
    for (row, slab) in descriptor[128..]
        .as_chunks::<64>()
        .0
        .iter()
        .zip(scene.slabs())
    {
        let mut h = blake3::Hasher::new();
        h.update(b"BSG1/slab")
            .update(&descriptor[64..96])
            .update(&row[32..56])
            .update(slab.bytes());
        assert_eq!(&row[..32], h.finalize().as_bytes());
    }
}

#[test]
fn nonsingular_endpoints_can_have_singular_midpoint() {
    let mut scene = fixture();
    let mut flipped = IDENTITY;
    flipped[0] = -1.;
    flipped[5] = -1.;
    let values = scene
        .resources
        .raw(
            10,
            [IDENTITY, flipped]
                .into_iter()
                .flatten()
                .flat_map(f32::to_le_bytes)
                .collect(),
        )
        .unwrap();
    let times = scene
        .resources
        .raw(5, [0., 1.].into_iter().flat_map(f32::to_le_bytes).collect())
        .unwrap();
    let h = scene
        .resources
        .motion(&Motion {
            n: 2,
            mode: 1,
            open: 0.,
            close: 1.,
            times,
            values,
        })
        .unwrap();
    scene.entities.get_mut(&id(1)).unwrap().motion = h;
    assert!(matches!(
        scene.build(),
        Err(Error::Invalid("uncertified motion interpolation"))
    ));
}
