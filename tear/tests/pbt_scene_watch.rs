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
                next.meshes.insert(hash, Arc::new(vec![mesh]));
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

/// A slow observer skips arbitrary commits; a fresh subscriber must still
/// get a complete scene even when all its buffers were reused by the actor.
#[tear_pbt::test(profile = "pr")]
fn playback_cursors() {
    property(r#gen::vec(r#gen::u8_range(0..=255), 8..=80), |_, ops| {
        let mut slow = Cursor::default();
        let mut seen = BTreeSet::new();
        let mut last = None;
        let mut layout = Arc::new(vec![json!({"name":"Rigid"})]);
        let mut mesh = Arc::new(vec![0]);
        for (frame, op) in ops.into_iter().enumerate() {
            if op & 1 != 0 {
                mesh = Arc::new(vec![op % 9]); // edit or revisit a prior shape
            }
            if op & 2 != 0 {
                layout = Arc::new(vec![json!({"name":"Rigid","parent":op % 3})]);
            }
            let hash = blake3::hash(&mesh).to_hex().to_string();
            let mut next = Snapshot {
                scene: json!({"frame":frame}),
                outliner: layout.clone(),
                ..Default::default()
            };
            next.objects.insert(
                "Rigid".into(),
                json!({
                    "name":"Rigid","mesh_hash":hash,"matrix_world":[frame]
                }),
            );
            next.meshes.insert(hash.clone(), mesh.clone());
            let next = Arc::new(next);
            let full = Cursor::default().advance(next.clone()).unwrap().unwrap();
            assert_eq!(full["outliner"], json!(*layout));
            assert_eq!(full["meshes"][0]["mesh_hash"], hash);
            if op & 4 == 0 {
                continue;
            }
            let patch = slow.advance_after(next, true).unwrap().unwrap();
            assert_eq!(patch["frame"], frame);
            assert_eq!(patch["objects"][0]["matrix_world"], json!([frame]));
            assert_eq!(
                patch.get("outliner").is_some(),
                last.as_ref() != Some(&layout)
            );
            assert_eq!(
                patch["meshes"].as_array().unwrap().len(),
                usize::from(seen.insert(hash))
            );
            last = Some(layout.clone());
        }
    })
    .seed(0x504c_4159)
    .property_id("P-WATCH-PLAYBACK")
    .title("coalesced frames preserve late and slow subscribers' independent histories")
    .check();
}

/// Every chunk is independently addressable. Reconstruct the full transform
/// and visibility streams across arbitrary split points and padding lengths.
#[tear_pbt::test(profile = "pr")]
fn playback_pack_chunks() {
    use ba_protocol::watch::{
        Frame,
        playback::{Layout, Range, SCHEMA},
    };
    fn check(ops: Vec<u8>) {
        let frames = ops.len();
        let n = usize::from(ops[0] % 7) + 1;
        let split = 1 + usize::from(ops[1]) % (frames - 1);
        let mut actual = vec![];
        for (start, end) in [(0, split), (split, frames)] {
            let range = Range {
                frame_start: Some(start as i32 + 1),
                frame_end: Some(end as i32),
                include_skin: None,
            };
            assert_eq!(range.resolve(1, frames as i32).unwrap().2, start == 0);
            let layout = Layout::new(end - start, n, 0, 0, 0).unwrap();
            assert_eq!(layout.camera_lenses % 4, 0);
            let mut bytes = vec![0; layout.bytes];
            for (f, &v) in ops[start..end].iter().enumerate() {
                for i in 0..n {
                    let p = f * n + i;
                    bytes[p * 64 + 48..p * 64 + 52]
                        .copy_from_slice(&(v as f32 + i as f32).to_le_bytes());
                    bytes[layout.visibility + p] = v & 1;
                }
            }
            let objects: Vec<_> = (0..n)
                .map(|i| json!({"name":i.to_string(),"index":i}))
                .collect();
            let mut h = json!({"schema":SCHEMA,"frame_start":start+1,"frame_end":end,"frame_count":end-start,
                "animated_objects":objects,"animated_cameras":[],"armatures":[],"skinned_meshes":[],
                "offsets":layout,"binary_bytes":bytes.len()});
            let mut wire = Vec::new();
            Frame {
                header: h.clone(),
                buffers: vec![bytes],
            }
            .write(&mut wire)
            .unwrap();
            let decoded = Frame::read(&mut &wire[..]).unwrap();
            let b = &decoded.buffers[0];
            for p in 0..(end - start) * n {
                let off = p * 64 + 48;
                actual.push((
                    f32::from_le_bytes(b[off..off + 4].try_into().unwrap()),
                    b[64 * n * (end - start) + p],
                ));
            }
            h["offsets"]["visibility"] = json!(layout.visibility + 1);
            assert!(Frame::lengths(&h).is_err());
        }
        let expected = ops
            .iter()
            .flat_map(|&v| (0..n).map(move |i| (v as f32 + i as f32, v & 1)))
            .collect::<Vec<_>>();
        assert_eq!(actual, expected);
    }
    property(r#gen::vec(r#gen::u8_range(0..=255), 3..=90), |_, ops| {
        check(ops)
    })
    .seed(0x5041_434b_0001)
    .property_id("P-PLAYBACK-PACK")
    .title("aligned playback chunks preserve samples and reject invalid offsets")
    .check();
}
