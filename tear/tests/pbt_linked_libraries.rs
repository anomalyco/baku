//! Model Blender's owner forest (including cycles and missing parents),
//! then exercise the actual linked transfer codec against an independent CAS.
use ba_commands::{render_export::resolve_linked, render_inputs::library_owners};
use ba_farm::{Device, Product, Recipe, manifest::Manifest};
use ba_protocol::farm::linked::Index;
use std::collections::BTreeSet;
use tear_pbt::prelude::*;

#[test]
fn library_graph_and_portability() {
    property(r#gen::vec(r#gen::u8_range(0..=255), 2..=28), |cx, graph| {
        let root = std::env::current_dir().unwrap();
        let shot = root.join("shots/s01/main.blend");
        let mut resolved = BTreeSet::new();
        for start in 0..graph.len() {
            // A missing node is different from the sentinel "shot".
            let edge = |node: usize| (graph[node] as usize) % (graph.len() + 2);
            let owners = library_owners(start, |node| {
                if node == graph.len() + 1 {
                    return Err("missing".into());
                }
                let parent = edge(node);
                let path = if parent == graph.len() {
                    format!("//../../assets/{node}.blend")
                } else if node % 2 == 0 {
                    format!("//.\\{node}.blend")
                } else {
                    format!("//{node}.blend")
                };
                Ok((node as i64, path, (parent != graph.len()).then_some(parent)))
            });
            let mut node = start;
            let mut seen = BTreeSet::new();
            while node < graph.len() && seen.insert(node) {
                node = edge(node);
            }
            if node == graph.len() {
                cx.collect("resolved");
                let path = owners.unwrap().iter().fold(shot.clone(), |base, raw| {
                    resolve_linked(raw, &base, Some(&root)).unwrap()
                });
                assert_eq!(path, root.join(format!("assets/{start}.blend")));
                resolved.insert(path);
            } else {
                cx.collect(if node > graph.len() {
                    "missing"
                } else {
                    "cycle"
                });
                assert!(owners.is_err());
            }
        }
        let name = format!("//{}secret.blend", "../".repeat(3 + graph[0] as usize));
        assert!(resolve_linked(&name, &shot, Some(&root)).is_err());
        assert!(resolve_linked(&name.replace("../", "..\\"), &shot, Some(&root)).is_err());
        assert!(resolved.len() <= graph.len());
    })
    .seed(0xdab512)
    .runs(250)
    .check();
}

#[test]
fn independent_file_leaves_survive_reordering_and_different_shot_sizes() {
    property(r#gen::vec(r#gen::u8_range(0..=255), 4..=40), |_, data| {
        let recipe = Recipe {
            product: Product::Sequence,
            device: Device::Cpu,
            width: 192,
            height: 160,
            percentage: 100,
            samples: 2,
        };
        let mut cache = BTreeSet::new();
        for i in 0..3 {
            let mut payload = vec![i; 4000 + i as usize * 1337];
            let mut files = vec![
                ("hero.blend".to_string(), data.clone()),
                ("props/a.png".to_string(), vec![5; 79]),
            ];
            if i == 1 {
                files.reverse();
            }
            let index = Index {
                scene: format!("shots/{i}/main.blend"),
                scene_len: payload.len(),
                files: files.iter().map(|(s, v)| (s.clone(), v.len())).collect(),
            };
            for (_, bytes) in &files {
                payload.extend_from_slice(bytes);
            }
            payload.extend(index.footer(payload.len()).unwrap());
            let m = Manifest::from_bytes(&payload, recipe).unwrap();
            let m = Manifest::decode(&m.encode().unwrap()).unwrap();
            m.verify(&payload).unwrap();
            for (j, chunk) in m.chunks.iter().enumerate() {
                let new = cache.insert(chunk.blake3);
                assert_eq!(new, i == 0 || j == 0 || j == 3);
                if matches!(j, 1 | 2) {
                    assert_eq!(m.chunk(j as u32, &payload).unwrap(), files[j - 1].1);
                }
            }
            payload[index.scene_len] ^= 1;
            assert!(m.verify(&payload).is_err());
        }
    })
    .seed(0x5b11)
    .runs(100)
    .check();
}

#[test]
fn overlapping_shot_renders_only_advance_the_verified_revision() {
    use ba_edit::{
        Project, Timeline,
        lineage::{Inputs, Scene},
    };
    use std::{fs, path::Path};
    property(r#gen::vec(r#gen::u8_range(0..=6), 8..=24), |cx, events| {
        let tmp = tempfile::tempdir().unwrap();
        let project = Project::open(tmp.path()).unwrap();
        project.init(Timeline::default()).unwrap();
        let dir = project.directory().join("shots/s01");
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("shot.blend");
        let scene = Scene::find(&path).unwrap().unwrap();
        let master = project.directory().join("hero.blend");
        let inputs = Inputs {
            libraries: vec![master.clone()],
            ..Default::default()
        };
        let mut disk = Some(1u8);
        let mut pin = disk;
        let mut loaded = disk;
        fs::write(&master, [1]).unwrap();
        let save = scene.begin_save(Path::new(""), None).unwrap();
        fs::write(&path, b"shot").unwrap();
        let saved = save.publish(&inputs).unwrap();
        let scene = Scene::find(&path).unwrap().unwrap();
        let hash = saved["blake3"].as_str().unwrap();
        for (n, event) in events.into_iter().enumerate() {
            cx.collect(format!("op-{event}"));
            match event {
                0 | 1 => {
                    let value = n as u8 + 2;
                    fs::write(&master, [value]).unwrap();
                    disk = Some(value);
                }
                2 => {
                    if disk.take().is_some() {
                        fs::remove_file(&master).unwrap();
                    }
                }
                3 => loaded = disk,
                4 => scene.rendered(&inputs, hash).unwrap(),
                _ => {
                    let receipts = [(
                        master.clone(),
                        loaded.map(|v| blake3::hash(&[v]).to_hex().to_string()),
                    )]
                    .into_iter()
                    .collect();
                    let checked = scene.check_render(Some(hash), &inputs, &receipts);
                    let fresh = disk.is_some() && disk == loaded;
                    assert_eq!(
                        checked.is_ok_and(|v| v.get("source_warnings").is_none()),
                        fresh
                    );
                    if fresh {
                        scene.refresh_libraries(&inputs, hash, &receipts).unwrap();
                        pin = loaded;
                    }
                }
            }
            let report = project.source_report().unwrap();
            assert_eq!(
                report["source_warnings"].as_array().unwrap().is_empty(),
                disk == pin
            );
        }
    })
    .seed(0x512a)
    .runs(50)
    .check();
}
