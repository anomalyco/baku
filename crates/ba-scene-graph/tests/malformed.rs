//! Recompute every digest up to the root so a corrupt producer with a valid
//! CAS table cannot bypass record-level checks. Fixture is small and acyclic.
mod common;
use ba_scene_graph::{wire::*, *};
use common::*;

fn tamper(s: &Snapshot, target: H, change: impl FnOnce(&mut [u8])) -> Error {
    let mut slabs: Vec<_> = s.slabs().map(|s| (s.entry, s.bytes().to_vec())).collect();
    change(&mut slabs.iter_mut().find(|x| x.0.hash == target).unwrap().1);
    let mut root = s.root();
    for _ in 0..64 {
        let mut updates = vec![];
        for (e, b) in &mut slabs {
            let h = slab_hash(e.kind, e.format, e.stride, e.count, b);
            if h != e.hash {
                if root == e.hash {
                    root = h;
                }
                updates.push((e.hash, h));
                e.hash = h;
            }
        }
        if updates.is_empty() {
            break;
        }
        for (_, b) in &mut slabs {
            for (old, new) in &updates {
                while let Some(i) = b.windows(32).position(|v| v == old) {
                    b[i..i + 32].copy_from_slice(new);
                }
            }
        }
    }
    slabs.sort_by_key(|s| s.0.hash);
    let mut d = s.descriptor();
    d[32..64].copy_from_slice(&root);
    for (row, (e, _)) in d[128..].as_chunks_mut::<64>().0.iter_mut().zip(&slabs) {
        row[..32].copy_from_slice(&e.hash);
        row[32..34].copy_from_slice(&e.kind.to_le_bytes());
        row[34..36].copy_from_slice(&e.format.to_le_bytes());
        row[36..40].copy_from_slice(&e.stride.to_le_bytes());
        row[40..48].copy_from_slice(&e.count.to_le_bytes());
        row[48..56].copy_from_slice(&e.byte_len.to_le_bytes());
    }
    let mut h = blake3::Hasher::new();
    h.update(b"BSG1/table").update(&d[..96]).update(&d[128..]);
    d[96..128].copy_from_slice(h.finalize().as_bytes());
    Validated::new(&d, slabs.iter().map(|x| x.1.as_slice()))
        .err()
        .expect("P-SG-3 malformed graph accepted")
}

#[test]
fn rehashed_semantic_corruption() {
    let s = fixture().build().unwrap();
    let entity = s.entity(id(1)).unwrap();
    let v = Validated::new(&s.descriptor(), s.slabs().map(Slab::bytes)).unwrap();
    let m = v.mesh(id(1)).unwrap();
    for f in [f32::NAN, f32::INFINITY, -0.] {
        assert!(matches!(
            tamper(&s, m.positions, |b| b[..4]
                .copy_from_slice(&f.to_le_bytes())),
            Error::Invalid("noncanonical float")
        ));
    }
    assert!(matches!(
        tamper(&s, m.indices, |b| b[..4].fill(255)),
        Error::Invalid("vertex index")
    ));
    assert!(matches!(
        tamper(&s, entity.name, |b| b[8] = 255),
        Error::Invalid(_)
    ));
    let entity_slab = s
        .slabs()
        .find(|s| s.entry.kind == 3 && s.bytes()[..16] == entity.id)
        .unwrap();
    assert!(matches!(
        tamper(&s, entity_slab.entry.hash, |b| b[16..32]
            .copy_from_slice(&entity.id)),
        Error::Depth
    ));
    assert!(matches!(
        tamper(&s, entity_slab.entry.hash, |b| b[200..232].fill(0)),
        Error::Invalid("orphan slab")
    ));
}
