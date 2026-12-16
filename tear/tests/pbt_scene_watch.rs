//! P-SCENE-WATCH: reconstruct a scene from patches, independently tracking
//! visible geometry, deletions, transform-only edits and all-time hash reuse.
use ba_commands::handlers::watch::{Cursor, Snapshot};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};
use tear_pbt::prelude::*;

#[tear_pbt::test(profile = "pr")]
fn scene_watch() {
    property(r#gen::vec(r#gen::u8_range(0..=255), 8..=128), |_, ops| {
        let mut cursor = Cursor::default();
        let mut seen = BTreeSet::new();
        let mut world = BTreeMap::new();
        let mut client = BTreeMap::<String, Value>::new();
        for op in ops {
            let name = (op % 6).to_string();
            let entry = world.entry(name.clone()).or_insert((0u8, 0u32, true));
            match op / 32 {
                0 => {
                    world.remove(&name);
                }
                1 | 2 => entry.2 = !entry.2,
                3 | 4 => entry.1 += 1,
                5 => entry.0 = 0,
                _ => entry.0 = op % 13,
            }
            let mut next = Snapshot {
                scene: json!({"frame":1,"camera":null,"blend_path":""}),
                ..Default::default()
            };
            for (name, &(mesh, x, visible)) in &world {
                if !visible {
                    continue;
                }
                let hash = blake3::hash(&[mesh]).to_hex().to_string();
                next.objects.insert(
                    name.clone(),
                    json!({"name":name,"mesh_hash":hash,"matrix_world":[x],"visible":true}),
                );
                next.meshes.insert(hash, vec![mesh]);
            }
            let expected: Vec<_> = next
                .meshes
                .keys()
                .filter(|h| seen.insert((*h).clone()))
                .cloned()
                .collect();
            let next = Arc::new(next);
            if let Some(header) = cursor.advance(next.clone()).unwrap() {
                let hashes: Vec<_> = header["meshes"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|m| m["mesh_hash"].as_str().unwrap())
                    .collect();
                assert_eq!(hashes, expected);
                for name in header["removed"].as_array().unwrap() {
                    assert!(client.remove(name.as_str().unwrap()).is_some());
                }
                for patch in header["objects"].as_array().unwrap() {
                    let obj = client
                        .entry(patch["name"].as_str().unwrap().into())
                        .or_insert_with(|| json!({}));
                    obj.as_object_mut()
                        .unwrap()
                        .extend(patch.as_object().unwrap().clone());
                }
            } else {
                assert!(expected.is_empty())
            }
            assert_eq!(client, next.objects);
            assert!(cursor.advance(next).unwrap().is_none());
        }
    })
    .seed(0x5343_454e_4501)
    .property_id("P-SCENE-WATCH")
    .title("scene patches reconstruct exactly and send each visible mesh once")
    .check();
}
