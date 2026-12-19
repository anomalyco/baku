mod common;
use ba_scene_graph::{lease::*, *};
use common::*;
use std::time::Instant;

#[test]
fn edit_10k() {
    let mut s = fixture();
    for i in 5..=10_000 {
        s.entities.insert(id(i), Entity::new(id(i)));
    }
    let initial = s.build().unwrap();
    let total: usize = initial.slabs().map(|s| s.bytes().len()).sum();
    let store = SceneStore::new(initial.clone());
    let mut times = vec![];
    let mut bytes = 0;
    for i in 0..101 {
        let mut e = Entity::new(id(5000));
        e.transform[3] = (i + 1) as f32;
        let req = CommitRequest {
            base_revision: i,
            actor_id: "agent".into(),
            ops: vec![e.into()],
        };
        let start = Instant::now();
        let receipt = store.commit(req).unwrap();
        times.push(start.elapsed());
        assert_eq!(receipt.changed_slabs.len(), 4);
        bytes = receipt.bytes_written;
    }
    times.sort();
    let head = store.head();
    assert_eq!(head.diff(&initial).count(), 4);
    let mut shared = 0;
    for s in initial.slabs().filter(|s| s.entry.kind == 3) {
        if let Some(new) = head.slab(s.entry.hash) {
            assert!(std::ptr::eq(new, s));
            shared += 1;
        }
    }
    assert_eq!(shared, 9999);
    eprintln!(
        "10k transform p50={:?}, p95={:?}; new payload={bytes} B / {total} B, shared={shared}",
        times[50], times[95]
    );
}

#[cfg(unix)]
fn peak_bytes() -> i64 {
    // SAFETY: getrusage initializes the output on success.
    let mut usage = std::mem::MaybeUninit::uninit();
    assert_eq!(
        unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) },
        0
    );
    let value = unsafe { usage.assume_init() }.ru_maxrss;
    if cfg!(target_os = "macos") {
        value
    } else {
        value * 1024
    }
}

#[test]
#[ignore = "5.12M triangles; run in release mode with --ignored --nocapture"]
fn mesh_5120k() {
    let mut scene = fixture();
    scene.meshes.insert(id(2), grid(1600));
    #[cfg(unix)]
    let before = peak_bytes();
    let start = Instant::now();
    let s = scene.build().unwrap();
    let build = start.elapsed();
    let wire = s.descriptor();
    let start = Instant::now();
    let view = Validated::new(&wire, s.slabs().map(Slab::bytes)).unwrap();
    let validate = start.elapsed();
    let epoch = Epoch::default();
    let start = Instant::now();
    let guard = epoch.lease(&s, Alignment::Cpu).unwrap();
    let seal = start.elapsed();
    let extent = guard
        .ticket()
        .entries
        .iter()
        .map(|l| l.allocation_len as usize)
        .sum();
    let start = Instant::now();
    let raw = guard.region().map(extent).unwrap();
    let map_only = start.elapsed();
    assert_eq!(raw.len(), extent);
    drop(raw);
    let start = Instant::now();
    let mapped = guard.map().unwrap();
    let map_validate = start.elapsed();
    let mesh = mapped.mesh(id(2)).unwrap();
    assert_eq!(mesh.triangles, 5_120_000);
    assert_eq!(mapped.bytes(mesh.indices), view.bytes(mesh.indices));
    assert_eq!(mapped.bytes(mesh.positions), view.bytes(mesh.positions));
    eprintln!(
        "5.12M: serialize+check={build:?}, validate={validate:?}, publish={seal:?}, RO map only={map_only:?}, RO map+validate={map_validate:?}"
    );
    #[cfg(unix)]
    eprintln!(
        "peak RSS={} B, increase over input={} B",
        peak_bytes(),
        peak_bytes() - before
    );
}
