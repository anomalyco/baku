//! P-FARM-6: verified CAS contents, never presence alone, satisfy a manifest.
//! One private FsStore per property run. Trial data is a pure function of
//! the draw; no assumption about eviction order, time or the database layout.
use super::farm_fixture::sequence;
use ba_farm::{
    manifest::{Chunk, Manifest},
    sha256,
    store::{Config, Store},
};
use tear_pbt::prelude::*;

#[tear_pbt::test(profile = "pr")]
fn p_farm_6_cas_integrity() {
    let root = tempfile::tempdir().unwrap();
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .max_blocking_threads(4)
        .enable_all()
        .build()
        .unwrap();
    let open = || {
        runtime
            .block_on(Store::open_with(
                root.path(),
                Config {
                    budget: Some(32 << 20),
                    ..Default::default()
                },
            ))
            .unwrap()
    };

    // Force a durable close/reopen. This prefix is the unchanged first
    // manifest leaf; a changed second leaf must not invalidate it.
    let prefix = vec![0x5a; 32 * 1024];
    let first = Chunk::new(&prefix);
    {
        let store = open();
        runtime.block_on(async {
            store.put(&first, &prefix).await.unwrap();
            store.close().await.unwrap();
        });
    }
    let store = open();
    assert_eq!(
        runtime.block_on(store.get(&first)).unwrap().as_deref(),
        Some(prefix.as_slice())
    );

    let cases = r#gen::tuple((
        r#gen::u64_range(0..=u64::MAX),
        r#gen::usize_range(1..=4096),
        r#gen::usize_range(0..=32767),
        r#gen::u8_range(0..=5),
    ));
    property(cases, |cx, (seed, len, bit, fault)| {
        let mut data = vec![0; len];
        blake3::Hasher::new()
            .update(&seed.to_le_bytes())
            .finalize_xof()
            .fill(&mut data);
        data[0] |= 0x80; // Reordering even a one-byte tail must change the stream.
        let leaf = Chunk::new(&data);
        assert_eq!(leaf.blake3, *blake3::hash(&data).as_bytes());
        assert_eq!(leaf.sha256, sha256(&data));
        assert_eq!(leaf.len as usize, data.len());

        let mut changed = data.clone();
        changed[(bit / 8) % len] ^= 1 << (bit % 8);
        let mut malformed = leaf;
        let mut bytes = data.clone();
        match fault {
            0 => {
                cx.collect("bit flip");
                bytes.clone_from(&changed);
            }
            1 => {
                cx.collect("truncate");
                bytes.pop();
            }
            2 => {
                cx.collect("extend");
                bytes.push(0);
            }
            3 => {
                cx.collect("length");
                malformed.len += 1;
            }
            4 => {
                cx.collect("SHA-256 only");
                malformed.sha256[bit % 32] ^= 1;
            }
            _ => {
                cx.collect("BLAKE3 only");
                malformed.blake3[bit % 32] ^= 1;
            }
        }
        let scene = [prefix.as_slice(), &data].concat();
        let manifest = Manifest::from_bytes(&scene, sequence(vec![1]).recipe).unwrap();
        assert_eq!(manifest.chunks, [first, leaf]);
        runtime.block_on(async {
            store.put(&leaf, &data).await.unwrap();
            let before = store.stats().await;
            store.put(&leaf, &data).await.unwrap();
            assert_eq!(store.stats().await.bytes, before.bytes, "duplicate import");
            assert!(malformed.check(&bytes).is_err());
            assert!(
                store.put(&malformed, &bytes).await.is_err(),
                "P-FARM-6: corrupt write"
            );
            if malformed != leaf {
                assert!(
                    store.get(&malformed).await.unwrap().is_none(),
                    "P-FARM-6: corrupt hit"
                );
                // A bad descriptor can evict the affected entry. Verified
                // reimport repairs it without invalidating other content.
                store.put(&leaf, &data).await.unwrap();
            }
            let other = Chunk::new(&changed);
            assert_ne!(other.blake3, leaf.blake3);
            store.put(&other, &changed).await.unwrap();
            let mut assembled = Vec::new();
            for part in &manifest.chunks {
                store.pin(part).await.unwrap();
                let hit = store.get(part).await.unwrap().expect("P-FARM-6: warm miss");
                part.check(&hit).unwrap();
                assembled.extend(hit);
                store.unpin(part).await.unwrap();
            }
            assert_eq!(store.stats().await.pinned, 0);
            assert!(assembled == scene);
            manifest.verify(&assembled).unwrap();
            let other_hit = store.get(&other).await.unwrap().unwrap();
            assert_eq!(other_hit, changed);
            assembled[prefix.len()..].copy_from_slice(&other_hit);
            assert!(
                manifest.verify(&assembled).is_err(),
                "P-FARM-6: foreign content"
            );
            assert!(manifest.verify(&[data, prefix.clone()].concat()).is_err());
            assert!(manifest.verify(&scene[..scene.len() - 1]).is_err());
        });
    })
    .example((42, 1, 0, 0))
    .example((777, 4096, 32767, 5))
    .seed(0x4641_524d_0006)
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-FARM-6")
    .title("BLAKE3 leaves survive reopen; bad chunks, descriptors and assemblies cannot win")
    .check();
    runtime.block_on(store.close()).unwrap();
}
