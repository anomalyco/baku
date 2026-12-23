//! The isolated Tear workspace forwards this target to the pure crate so
//! a scene-only run never requires a native build or acquires a GPU.
#![allow(unexpected_cfgs)]
#[cfg(not(feature = "standalone-pbt"))]
#[test]
fn scene_graph_properties() {
    let status = std::process::Command::new(env!("CARGO"))
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
        .args([
            "test",
            "--locked",
            "-p",
            "ba-scene-graph",
            "--test",
            "pbt_scene_graph",
        ])
        .status()
        .unwrap();
    assert!(status.success(), "P-SG-1..6");
}
#[cfg(feature = "standalone-pbt")]
#[path = "../../crates/ba-scene-graph/tests/common/mod.rs"]
mod common;
#[cfg(feature = "standalone-pbt")]
mod bsg {
    use super::common::*;
    use ba_scene_graph::{lease::*, *};
    use std::{
        io::{Read, Write},
        process::{Command, Stdio},
        sync::Barrier,
        thread,
    };

    fn random(x: &mut u64) -> u32 {
        *x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*x >> 32) as u32
    }
    fn request(base_revision: u64, actor: &str, ops: Vec<SceneOp>) -> CommitRequest {
        CommitRequest {
            base_revision,
            actor_id: actor.into(),
            ops,
        }
    }
    fn moved(mut e: Entity, x: f32) -> SceneOp {
        e.transform[3] = x;
        e.into()
    }

    /// P-SG-1: raw descriptor (including table hash), root and payload order.
    #[test]
    fn p_sg_1() {
        for seed in 0..1000 {
            let mut state = seed;
            let mut a = Scene::default();
            let mut b = Scene::default();
            let mut shuffled = vec![];
            for n in 1..=8 {
                let mut e = Entity::new(id(n * 256 + (random(&mut state) % 4)));
                e.transform[3] = random(&mut state) as f32;
                a.entities.insert(e.id, e.clone());
                e.transform[7] = -0.;
                shuffled.insert(random(&mut state) as usize % n as usize, e);
            }
            for e in shuffled {
                b.entities.insert(e.id, e);
            }
            let (a, b) = (a.build().unwrap(), b.build().unwrap());
            assert_eq!(a.root(), b.root(), "P-SG-1 seed {seed}");
            assert_eq!(a.descriptor(), b.descriptor(), "P-SG-1 seed {seed}");
        }
    }

    /// P-SG-2: both entity and geometry paths; unchanged entities share storage.
    #[test]
    fn p_sg_2() {
        let mut scene = fixture();
        for n in 5..=64 {
            scene.entities.insert(id(n), Entity::new(id(n)));
        }
        let initial = scene.build().unwrap();
        let mesh_base = fixture().build().unwrap();
        let mut state = 5;
        for seed in 1..=1000 {
            let store = SceneStore::new(initial.clone());
            let key = id(random(&mut state) % 64 + 1);
            let op = moved(initial.entity(key).unwrap(), seed as f32);
            let receipt = store.commit(request(0, "agent", vec![op])).unwrap();
            let next = store.head();
            assert_eq!(
                receipt.changed_slabs,
                next.diff(&initial).collect::<Vec<_>>(),
                "P-SG-2"
            );
            assert_eq!(receipt.changed_slabs.len(), 4);
            let mut m = fixture();
            m.meshes.get_mut(&id(1)).unwrap().positions[0][0] = seed as f32;
            let other = m.build().unwrap();
            let diff = other
                .diff(&mesh_base)
                .map(|h| other.slab(h).unwrap().entry.kind)
                .collect::<Vec<_>>();
            assert!(diff.len() <= 4, "P-SG-2 mesh {diff:?}");
        }
    }

    fn resign(wire: &mut [u8]) {
        let mut h = blake3::Hasher::new();
        h.update(b"BSG1/table")
            .update(&wire[..96])
            .update(&wire[128..]);
        wire[96..128].copy_from_slice(h.finalize().as_bytes());
    }

    /// P-SG-3: malformed wire plus digest-valid semantic failures. Test inputs
    /// reach the record validators rather than stopping at a checksum mismatch.
    #[test]
    fn p_sg_3() {
        let s = fixture().build().unwrap();
        let original = s.descriptor();
        let invalid = |d: &[u8]| Validated::new(d, s.slabs().map(Slab::bytes)).is_err();
        assert!(!invalid(&original));
        let epoch = Epoch::default();
        let guard = epoch.lease(&s, Alignment::Cpu).unwrap();
        let mut rng = 42;
        for _ in 0..1000 {
            let mut wire = original.clone();
            let i = random(&mut rng) as usize % wire.len();
            wire[i] ^= 1 << (random(&mut rng) % 8);
            assert!(invalid(&wire), "P-SG-3 byte {i}");
            assert!(invalid(&original[..i]));
            let mut ticket = guard.ticket().clone();
            let j = 1 + random(&mut rng) as usize % (ticket.entries.len() - 1);
            ticket.entries[j].offset = ticket.entries[j - 1].offset;
            assert!(ReadLease::map(guard.region(), &ticket, &original, Alignment::Cpu).is_err());
        }
        for i in [
            8,
            24,
            28,
            64,
            128 + 34,
            128 + 36,
            128 + 40,
            128 + 48,
            128 + 56,
        ] {
            let mut wire = original.clone();
            wire[i..i + 4].fill(255);
            resign(&mut wire);
            assert!(invalid(&wire), "P-SG-3 field {i}");
        }
        let mut wire = original.clone();
        wire[128..256].rotate_left(64);
        resign(&mut wire);
        assert!(invalid(&wire));
        let mut wire = original.clone();
        wire[24..28].copy_from_slice(&262145u32.to_le_bytes());
        resign(&mut wire);
        assert!(invalid(&wire));
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut scene = fixture();
            scene.meshes.get_mut(&id(2)).unwrap().positions[0][1] = bad;
            assert!(scene.build().is_err());
        }
        let mut scene = fixture();
        scene.meshes.get_mut(&id(1)).unwrap().indices[1][0] = 8;
        assert!(scene.build().is_err());
        let mut scene = fixture();
        scene.entities.get_mut(&id(1)).unwrap().parent = id(2);
        scene.entities.get_mut(&id(2)).unwrap().parent = id(1);
        assert!(matches!(scene.build(), Err(Error::Depth)));
        let mut scene = Scene::default();
        for n in 1..=65 {
            let mut e = Entity::new(id(n));
            e.parent = id(n - 1);
            scene.entities.insert(e.id, e);
        }
        // Iterative parent validation accepts deep acyclic chains. Closing
        // that same chain must still fail, independent of traversal depth.
        let deep = scene.clone().build().unwrap();
        assert_eq!(deep.entity(id(65)).unwrap().parent, id(64));
        scene.entities.get_mut(&id(1)).unwrap().parent = id(65);
        assert!(matches!(scene.build(), Err(Error::Depth)));
        assert!(shader::validate_strings(&[1, 0, 0, 0, 1, 0, 0, 0, 255]).is_err());
    }

    /// P-SG-4: 100 independent histories; agent and extension race on each base.
    #[test]
    fn p_sg_4() {
        for seed in 0..100 {
            let mut rng = seed;
            let mut s = Scene::default();
            for n in 1..=32 {
                s.entities.insert(id(n), Entity::new(id(n)));
            }
            let store = SceneStore::new(s.build().unwrap());
            for step in 1..=10 {
                let head = store.head();
                let base = head.revision();
                let a = id(random(&mut rng) % 10 + 1);
                let b = if random(&mut rng).is_multiple_of(2) {
                    a
                } else {
                    id(random(&mut rng) % 10 + 11)
                };
                let x = step as f32;
                let barrier = Barrier::new(2);
                let run = |actor, key, x| {
                    let op = moved(head.entity(key).unwrap(), x);
                    barrier.wait();
                    store.commit(request(base, actor, vec![op]))
                };
                let (ra, rb) = thread::scope(|scope| {
                    let left = scope.spawn(|| run("agent", a, x));
                    let right = run("ui-ext", b, -x);
                    (left.join().unwrap(), right)
                });
                let after = store.head();
                if a == b {
                    let expected = if ra.is_ok() { x } else { -x };
                    let err = match (ra, rb) {
                        (Ok(_), Err(e)) | (Err(e), Ok(_)) => e,
                        _ => panic!("P-SG-4 seed {seed}"),
                    };
                    assert_eq!(err.conflicting_entities, vec![a]);
                    assert_eq!(after.entity(a).unwrap().transform[3], expected);
                    assert_eq!(after.revision(), base + 1);
                } else {
                    ra.unwrap();
                    rb.unwrap();
                    assert_eq!(after.entity(a).unwrap().transform[3], x);
                    assert_eq!(after.entity(b).unwrap().transform[3], -x);
                    assert_eq!(after.revision(), base + 2);
                }
                let err = store
                    .commit(request(
                        base,
                        "stale",
                        vec![SceneOp::Delete(a), SceneOp::Delete(id(32))],
                    ))
                    .unwrap_err();
                assert_eq!(err.conflicting_entities, vec![a]);
                assert_eq!(store.head().root(), after.root());
            }
        }
    }

    /// P-SG-5: a deliberately lagging subscriber pins an old snapshot while
    /// publication and retirement race. Each stream is a complete ordered log.
    #[test]
    fn p_sg_5() {
        let mut scene = Scene::default();
        scene.entities.insert(id(1), Entity::new(id(1)));
        let store = SceneStore::new(scene.build().unwrap());
        let epoch = Epoch::default();
        let first = epoch.lease(&store.head(), Alignment::Cpu).unwrap();
        epoch.publish(first.map().unwrap());
        drop(first);
        let old = epoch.pin().unwrap();
        let start = Barrier::new(4);
        thread::scope(|scope| {
            for (index, name) in ["ui", "renderer", "qa"].into_iter().enumerate() {
                let mut sub = store.subscribe(name);
                let (store, epoch, start) = (&store, &epoch, &start);
                scope.spawn(move || {
                    let mut rng = index as u64;
                    let mut pins = vec![];
                    start.wait();
                    for rev in 1..=400 {
                        let event = loop {
                            if let Some(delta) = sub.try_recv() {
                                break delta;
                            }
                            if store.head().revision() >= 400 {
                                break sub.try_recv().expect("P-SG-5 missing delta");
                            }
                            thread::yield_now();
                        };
                        assert_eq!((event.revision, event.parent_revision), (rev, rev - 1));
                        assert_eq!(event.modified_entities, vec![id(1)]);
                        assert_eq!(store.pin(rev).unwrap().root(), event.root);
                        let past = random(&mut rng) as u64 % rev;
                        let p = store.pin(past).unwrap();
                        assert_eq!(p.entity(id(1)).unwrap().transform[3], past as f32);
                        let read = epoch.pin().unwrap();
                        assert_eq!(
                            read.entity(id(1)).unwrap().transform[3],
                            read.revision() as f32
                        );
                        if random(&mut rng).is_multiple_of(5) {
                            pins.push(read);
                        }
                        if random(&mut rng).is_multiple_of(11) {
                            pins.clear();
                        }
                    }
                    assert!(sub.try_recv().is_none());
                });
            }
            start.wait();
            for rev in 1..=400 {
                store
                    .commit(request(
                        rev - 1,
                        "agent",
                        vec![moved(Entity::new(id(1)), rev as f32)],
                    ))
                    .unwrap();
                let g = epoch.lease(&store.head(), Alignment::Cpu).unwrap();
                epoch.publish(g.map().unwrap());
            }
        });
        assert_eq!(old.entity(id(1)).unwrap().transform[3], 0.);
        epoch.retire();
        assert_eq!(epoch.live_regions(), 1);
        drop(old);
        assert_eq!((epoch.live_leases(), epoch.live_regions()), (0, 0));
    }

    fn transport_fixture() -> Snapshot {
        let mut scene = fixture();
        let mut rng = 857;
        for i in 5..=1004 {
            let mut e = Entity::new(id(i));
            e.transform[3] = random(&mut rng) as f32;
            e.visibility = random(&mut rng) & 63;
            e.geometry = id(1 + random(&mut rng) % 2);
            scene.entities.insert(e.id, e);
        }
        scene.build().unwrap()
    }

    fn child() {
        let mut data = vec![];
        std::io::stdin().read_to_end(&mut data).unwrap();
        let handle = u64::from_le_bytes(data[..8].try_into().unwrap());
        let address = u64::from_le_bytes(data[8..16].try_into().unwrap());
        let offset = 24 + u64::from_le_bytes(data[16..24].try_into().unwrap()) as usize;
        let ticket = LeaseDescriptor::decode(&data[24..offset]).unwrap();
        #[cfg(unix)]
        let region = {
            use std::os::fd::FromRawFd;
            // SAFETY: parent installed the immutable file at this owned FD before exec.
            unsafe { Region::from_file(std::fs::File::from_raw_fd(handle as i32)).unwrap() }
        };
        #[cfg(windows)]
        let region = {
            use std::os::windows::io::{FromRawHandle, OwnedHandle};
            // SAFETY: the parent duplicated this RO section into this process.
            unsafe { Region::from_handle(OwnedHandle::from_raw_handle(handle as _)).unwrap() }
        };
        let map = || ReadLease::map(&region, &ticket, &data[offset..], Alignment::Cpu).unwrap();
        let first = map();
        let pointer = |m: &ReadLease| m.bytes(m.root()).unwrap().as_ptr() as u64;
        let read = if pointer(&first) == address {
            map()
        } else {
            first
        };
        assert_ne!(pointer(&read), address);
        let local = transport_fixture();
        assert_eq!(read.root(), local.root());
        for i in 5..=1004 {
            assert_eq!(
                read.entity(id(i)),
                local.entity(id(i)),
                "P-SG-6 instance {i}"
            );
        }
        assert_eq!(read.revision(), 0);
        for s in local.slabs() {
            assert_eq!(read.bytes(s.entry.hash).unwrap(), s.bytes(), "P-SG-6");
        }
        assert_eq!(read.mesh(id(1)).unwrap().triangles, 12);
        if std::env::var_os("BSG_HOLD").is_some() {
            println!("PINNED");
            std::io::stdout().flush().unwrap();
            thread::park();
        }
    }

    /// P-SG-6: exec with an out-of-band OS capability and no scene files.
    #[test]
    fn p_sg_6() {
        if std::env::var_os("BSG_CHILD").is_some() {
            child();
            return;
        }
        let epoch = Epoch::default();
        let s = transport_fixture();
        for crash in [false, true] {
            let guard = epoch.lease(&s, Alignment::Cpu).unwrap();
            let read = guard.map().unwrap();
            let mut cmd = Command::new(std::env::current_exe().unwrap());
            cmd.args(["--exact", "bsg::p_sg_6", "--nocapture"])
                .env("BSG_CHILD", "1")
                .stdin(Stdio::piped());
            if crash {
                cmd.env("BSG_HOLD", "1").stdout(Stdio::piped());
            }
            #[cfg(unix)]
            let handle = {
                use std::os::{
                    fd::{AsFd, AsRawFd},
                    unix::process::CommandExt,
                };
                let fd = guard.region().as_fd().as_raw_fd();
                // SAFETY: fcntl is async-signal-safe; only the child FD table is changed.
                unsafe {
                    cmd.pre_exec(move || {
                        if libc::fcntl(fd, libc::F_SETFD, 0) < 0 {
                            return Err(std::io::Error::last_os_error());
                        }
                        Ok(())
                    });
                }
                fd as u64
            };
            let mut proc = cmd.spawn().unwrap();
            #[cfg(windows)]
            let handle = guard.region().duplicate_to(&proc).unwrap() as u64;
            let ticket = guard.ticket().encode().unwrap();
            let mut pipe = proc.stdin.take().unwrap();
            for v in [
                handle,
                read.bytes(s.root()).unwrap().as_ptr() as u64,
                ticket.len() as u64,
            ] {
                pipe.write_all(&v.to_le_bytes()).unwrap();
            }
            pipe.write_all(&ticket).unwrap();
            pipe.write_all(guard.descriptor()).unwrap();
            drop(pipe);
            let stdout = proc.stdout.take();
            let mut remote = guard.track(proc);
            if crash {
                use std::io::{BufRead, BufReader};
                assert!(
                    BufReader::new(stdout.unwrap())
                        .lines()
                        .any(|l| l.unwrap().contains("PINNED"))
                );
                assert!(remote.try_reap().unwrap().is_none());
                remote.kill().unwrap();
            }
            assert_ne!(remote.reap().unwrap().success(), crash);
            assert_eq!(epoch.live_leases(), 0);
            assert_eq!(epoch.live_regions(), 1);
            assert_eq!(read.root(), s.root());
            drop(read);
            assert_eq!(epoch.live_regions(), 0);
        }
    }
}
