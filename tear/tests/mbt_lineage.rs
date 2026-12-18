//! Shrinkable programs against the on-disk source API. Our reference model
//! only remembers filenames, the strict switch and two broken-input bits.
use ba_edit::{
    Project, Timeline,
    lineage::{Fluid, Inputs, Scene},
};
use std::{fs, path::Path};
use tear_pbt::prelude::*;

#[derive(Default)]
struct Model {
    files: Vec<String>,
    active: usize,
    missing: bool,
    changed: bool,
}

#[test]
fn source_lineage() {
    property(
        r#gen::vec(
            r#gen::tuple((r#gen::u8_range(0..=2), r#gen::u8_range(0..=9))),
            18..=42,
        ),
        |cx, program| {
            let tmp = tempfile::tempdir().unwrap();
            let project = Project::open(tmp.path()).unwrap();
            project.init(Timeline::default()).unwrap();
            let root = project.directory();
            let mut shots: [Model; 3] = Default::default();
            let mut strict = false;
            for (n, op) in program {
                cx.collect(format!("op-{op}"));
                let shot = &mut shots[n as usize];
                let id = format!("shot{n}");
                let folder = root.join("shots").join(&id);
                let rig = folder.join("rig.dat");
                let cache = folder.join("blood");
                let frame = cache.join("frame_0001.bfluid");
                let inputs = Inputs {
                    libraries: vec![rig.clone()],
                    caches: vec![Fluid {
                        path: cache.clone(),
                        spray: false,
                        frames: vec![1],
                    }],
                };
                if shot.files.is_empty() {
                    fs::create_dir_all(&cache).unwrap();
                    fs::write(&rig, b"original").unwrap();
                    fs::write(&frame, b"baked").unwrap();
                    fs::write(cache.join("recipe.json"), br#"{"scenario":"blood_spray"}"#).unwrap();
                }
                if shot.files.is_empty() || op < 2 {
                    let name = format!("shots/{id}/v{}.blend", shot.files.len());
                    let path = root.join(&name);
                    let origin = shot
                        .files
                        .get(shot.active)
                        .map(|file| root.join(file))
                        .unwrap_or_default();
                    let hash = Scene::find(&origin).unwrap().map(|s| {
                        s.check(None, None).unwrap()["blake3"]
                            .as_str()
                            .unwrap()
                            .to_owned()
                    });
                    let save = Scene::find(&path)
                        .unwrap()
                        .unwrap()
                        .begin_save(&origin, hash.as_deref())
                        .unwrap();
                    fs::write(&path, &name).unwrap();
                    fs::write(&rig, "original").unwrap();
                    save.publish(&inputs).unwrap();
                    shot.changed = false;
                    shot.active = shot.files.len();
                    shot.files.push(name);
                } else {
                    match op {
                        2 => {
                            strict = !strict;
                            let file = root.join("project.json");
                            let mut doc: serde_json::Value =
                                serde_json::from_slice(&fs::read(&file).unwrap()).unwrap();
                            doc["canonical_lock"] = strict.into();
                            fs::write(&file, serde_json::to_vec(&doc).unwrap()).unwrap();
                        }
                        3 => {
                            shot.active = (shot.active + 1) % shot.files.len();
                            project
                                .resolve_source(&id, Some(&shot.files[shot.active]))
                                .unwrap();
                        }
                        4 => {
                            if shot.missing {
                                fs::write(&frame, b"baked").unwrap();
                            } else {
                                fs::remove_file(&frame).unwrap();
                            }
                            shot.missing = !shot.missing;
                        }
                        5 => {
                            shot.changed = !shot.changed;
                            fs::write(&rig, if shot.changed { "edited" } else { "original" })
                                .unwrap();
                        }
                        6 => {
                            assert!(Scene::find(&root.join("scratch.blend")).unwrap().is_none());
                        }
                        7 if shot.missing => {
                            let path = root.join(&shot.files[shot.active]);
                            let scene = Scene::find(&path).unwrap().unwrap();
                            let name = format!("shots/{id}/blood");
                            let repair = scene.repair(&name, &inputs).unwrap().unwrap();
                            assert_eq!(repair.end, 1);
                            assert_eq!(repair.config()["scenario"], "blood_spray");
                            fs::write(&frame, b"baked").unwrap();
                            repair.publish(&scene, &inputs).unwrap();
                            shot.missing = false;
                        }
                        8 => {
                            let mut bad = inputs.clone();
                            bad.caches[0].path = cache.join("../escape");
                            let scene = Scene::find(&root.join(&shot.files[shot.active]))
                                .unwrap()
                                .unwrap();
                            assert!(scene.check(None, Some(&bad)).is_err());
                        }
                        #[cfg(unix)]
                        9 => {
                            let out = tempfile::tempdir().unwrap();
                            let recipe = cache.join("recipe.json");
                            fs::remove_file(&recipe).unwrap();
                            std::os::unix::fs::symlink(out.path().join("recipe.json"), &recipe)
                                .unwrap();
                            let scene = Scene::find(&root.join(&shot.files[shot.active]))
                                .unwrap()
                                .unwrap();
                            assert!(scene.check(None, Some(&inputs)).is_err());
                            fs::remove_file(&recipe).unwrap();
                            fs::write(recipe, br#"{"scenario":"blood_spray"}"#).unwrap();
                        }
                        _ => (),
                    }
                }
                let active = Scene::open(&root.join(&id), Path::new(""))
                    .unwrap()
                    .unwrap();
                assert_eq!(active.path(), root.join(&shot.files[shot.active]));
                assert_eq!(active.strict, strict);
                let receipt = active.check(None, Some(&inputs)).unwrap();
                assert!(receipt.get("stale_scene").is_none());
                assert_eq!(
                    receipt.get("source_warnings").is_some(),
                    shot.missing || shot.changed
                );
                if shot.files.len() > 1 {
                    let old =
                        Scene::find(&root.join(&shot.files[(shot.active + 1) % shot.files.len()]))
                            .unwrap()
                            .unwrap();
                    let report = old.check(None, Some(&inputs)).unwrap();
                    assert_eq!(
                        report["stale_scene"]["canonical"],
                        receipt["canonical_path"]
                    );
                    assert_eq!(old.strict, strict);
                    if !strict {
                        old.rendered(&inputs, report["blake3"].as_str().unwrap())
                            .unwrap();
                    }
                    assert_eq!(
                        project.resolve_source(&id, None).unwrap()["canonical_path"],
                        receipt["canonical_path"]
                    );
                }
                let report = project.source_report().unwrap();
                assert_eq!(
                    report["source_warnings"].as_array().unwrap().len(),
                    shots
                        .iter()
                        .map(|s| usize::from(s.missing) + usize::from(s.changed))
                        .sum::<usize>()
                );
            }
        },
    )
    .title("Save, supersede, stale render, policy, rollback, missing cache and rig drift")
    .seed(0xba_5109)
    .runs(50)
    .check();
}
