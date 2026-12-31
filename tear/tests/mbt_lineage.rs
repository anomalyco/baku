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

use serde_json::{Value, json};

fn save_shot(path: &Path, origin: &Path, content: &[u8], inputs: &Inputs) -> Value {
    let save = Scene::find(path)
        .unwrap()
        .expect("shot location")
        .begin_save(origin, None)
        .unwrap();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, content).unwrap();
    save.publish(inputs).unwrap()
}

fn flip_hex_bit(value: &str) -> String {
    let mut bytes = value.as_bytes().to_vec();
    let digit = match bytes[0] {
        b'0'..=b'9' => bytes[0] - b'0',
        b'a'..=b'f' => bytes[0] - b'a' + 10,
        b'A'..=b'F' => bytes[0] - b'A' + 10,
        _ => panic!("not a hex digest: {value}"),
    };
    bytes[0] = b"0123456789abcdef"[usize::from(digit ^ 1)];
    String::from_utf8(bytes).unwrap()
}

fn make_shot(root: &Path, id: &str, lib: &Path, seed: u8) -> (std::path::PathBuf, Inputs) {
    let folder = root.join("shots").join(id);
    let cache = folder.join("blood");
    fs::create_dir_all(&cache).unwrap();
    fs::write(cache.join("frame_0001.bfluid"), [seed, 1]).unwrap();
    fs::write(cache.join("frame_0002.bfluid"), [seed, 2]).unwrap();
    fs::write(cache.join("recipe.json"), br#"{"scenario":"blood_spray"}"#).unwrap();
    if !lib.exists() {
        fs::write(lib, [seed, 0]).unwrap();
    }
    let inputs = Inputs {
        libraries: vec![lib.to_path_buf()],
        caches: vec![Fluid {
            path: cache,
            spray: false,
            frames: vec![1, 2],
        }],
    };
    (folder.join("scene.blend"), inputs)
}

#[test]
fn lineage_receipts_detect_tampering_and_swaps() {
    let tmp = tempfile::tempdir().unwrap();
    let project = Project::open(tmp.path()).unwrap();
    project.init(Timeline::default()).unwrap();
    let root = project.directory().to_path_buf();
    let lib_a = root.join("rig.blend");
    let lib_b = root.join("other.blend");
    let (path_a, inputs_a) = make_shot(&root, "alpha", &lib_a, 1);
    let (path_b, inputs_b) = make_shot(&root, "beta", &lib_b, 9);
    let hash_a = save_shot(&path_a, Path::new(""), b"alpha-scene", &inputs_a)["blake3"]
        .as_str()
        .unwrap()
        .to_string();
    let hash_b = save_shot(&path_b, Path::new(""), b"beta-scene", &inputs_b)["blake3"]
        .as_str()
        .unwrap()
        .to_string();
    let report = project.source_report().unwrap();
    assert_eq!(report["shots_checked"], 2);
    assert_eq!(report["source_warnings"], json!([]));

    let index = root.join(".baku-edit/lineage.json");
    let pristine = fs::read(&index).unwrap();
    let restore = || fs::write(&index, &pristine).unwrap();
    let read_doc = || -> Value { serde_json::from_slice(&fs::read(&index).unwrap()).unwrap() };
    let write_doc = |doc: &Value| {
        fs::write(&index, serde_json::to_vec(doc).unwrap()).unwrap();
    };

    // Output digest: one bit flips the recorded scene identity.
    restore();
    let mut doc = read_doc();
    let original = doc["alpha"]["current"]["blake3"]
        .as_str()
        .unwrap()
        .to_string();
    doc["alpha"]["current"]["blake3"] = json!(flip_hex_bit(&original));
    write_doc(&doc);
    let report = project.source_report().unwrap();
    assert!(
        report["source_warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w["shot"] == "alpha" && w["reason"] == "missing_or_changed_scene"),
        "{report:#}"
    );
    assert!(
        Scene::open(&root.join("alpha"), Path::new(""))
            .unwrap()
            .unwrap()
            .check(None, Some(&inputs_a))
            .is_err()
    );
    assert!(project.resolve_source("alpha", None).is_err());
    assert!(
        Scene::find(&path_b)
            .unwrap()
            .unwrap()
            .check(None, Some(&inputs_b))
            .unwrap()
            .get("source_warnings")
            .is_none()
    );

    // Input digest: a library pin flipped must report changed_library.
    restore();
    let mut doc = read_doc();
    {
        let libs = doc["alpha"]["current"]["dependencies"]["libraries"]
            .as_object_mut()
            .unwrap();
        let key = libs.keys().next().unwrap().clone();
        let value = libs[&key].as_str().unwrap().to_string();
        libs.insert(key, json!(flip_hex_bit(&value)));
    }
    write_doc(&doc);
    let report = project.source_report().unwrap();
    assert!(
        report["source_warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w["shot"] == "alpha" && w["reason"] == "changed_library"),
        "{report:#}"
    );
    let checked = Scene::find(&path_a)
        .unwrap()
        .unwrap()
        .check(None, Some(&inputs_a))
        .unwrap();
    assert_eq!(checked["source_warnings"][0]["reason"], "changed_library");

    // Frame digest: one flipped bit in a cached frame hash.
    restore();
    let mut doc = read_doc();
    {
        let frames = doc["alpha"]["current"]["dependencies"]["caches"][0]["frames"]
            .as_object_mut()
            .unwrap();
        let key = frames.keys().next().unwrap().clone();
        let value = frames[&key].as_str().unwrap().to_string();
        frames.insert(key, json!(flip_hex_bit(&value)));
    }
    write_doc(&doc);
    let report = project.source_report().unwrap();
    assert!(
        report["source_warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w["shot"] == "alpha" && w["reason"] == "changed_bfluid_cache"),
        "{report:#}"
    );
    let checked = Scene::find(&path_a)
        .unwrap()
        .unwrap()
        .check(None, Some(&inputs_a))
        .unwrap();
    assert_eq!(
        checked["source_warnings"]
            .as_array()
            .unwrap()
            .iter()
            .find(|w| w["path"] == "shots/alpha/blood")
            .unwrap()["reason"],
        "changed_bfluid_cache"
    );

    // Swapping cache frame receipts between two different runs is detected.
    restore();
    let mut doc = read_doc();
    let beta_frames = doc["beta"]["current"]["dependencies"]["caches"][0]["frames"].clone();
    doc["alpha"]["current"]["dependencies"]["caches"][0]["frames"] = beta_frames;
    write_doc(&doc);
    let report = project.source_report().unwrap();
    assert!(
        report["source_warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w["shot"] == "alpha" && w["reason"] == "changed_bfluid_cache"),
        "{report:#}"
    );
    assert!(
        !report["source_warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w["shot"] == "beta"),
        "{report:#}"
    );

    // Tampered recipe digest must never authorize auto-bake of a changed cache.
    restore();
    let mut doc = read_doc();
    {
        let recipe = doc["alpha"]["current"]["dependencies"]["caches"][0]["recipe"]
            .as_object_mut()
            .unwrap();
        let value = recipe["blake3"].as_str().unwrap().to_string();
        recipe.insert("blake3".into(), json!(flip_hex_bit(&value)));
    }
    write_doc(&doc);
    let frame_one = root.join("shots/alpha/blood/frame_0001.bfluid");
    let saved_frame = fs::read(&frame_one).unwrap();
    fs::write(&frame_one, b"tampered-frame").unwrap();
    let checked = Scene::find(&path_a)
        .unwrap()
        .unwrap()
        .check(None, Some(&inputs_a))
        .unwrap();
    let warning = checked["source_warnings"]
        .as_array()
        .unwrap()
        .iter()
        .find(|w| w["path"] == "shots/alpha/blood")
        .unwrap();
    assert_eq!(warning["reason"], "changed_bfluid_cache");
    assert_eq!(warning["auto_bake"], false);
    assert!(
        Scene::find(&path_a)
            .unwrap()
            .unwrap()
            .repair("shots/alpha/blood", &inputs_a)
            .unwrap()
            .is_none(),
        "tampered recipe authorized auto-bake"
    );
    fs::write(&frame_one, &saved_frame).unwrap();

    // Truncated or appended lineage bytes are rejected, never treated as empty.
    for bad in [pristine[..pristine.len() / 2].to_vec(), {
        let mut extended = pristine.clone();
        extended.extend_from_slice(b"\0trailing");
        extended
    }] {
        fs::write(&index, &bad).unwrap();
        assert!(project.source_report().is_err());
        assert!(
            Scene::find(&path_a)
                .unwrap()
                .unwrap()
                .check(None, Some(&inputs_a))
                .is_err()
        );
        assert!(Scene::open(&root.join("alpha"), Path::new("")).is_err());
    }

    // Escaping canonical path is rejected rather than read from outside.
    restore();
    let mut doc = read_doc();
    doc["alpha"]["current"]["path"] = json!("../escape.blend");
    write_doc(&doc);
    let report = project.source_report().unwrap();
    assert!(
        report["source_warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w["shot"] == "alpha" && w["reason"] == "missing_or_changed_scene"),
        "{report:#}"
    );
    assert!(project.resolve_source("alpha", None).is_err());
    assert!(Scene::open(&root.join("alpha"), Path::new("")).is_err());

    // Swapping the whole scene receipt from another shot is a mismatch.
    restore();
    let mut doc = read_doc();
    doc["alpha"]["current"]["blake3"] = json!(hash_b);
    write_doc(&doc);
    assert_ne!(hash_a, hash_b);
    let report = project.source_report().unwrap();
    assert!(
        report["source_warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w["shot"] == "alpha" && w["reason"] == "missing_or_changed_scene"),
        "{report:#}"
    );
    assert!(
        Scene::open(&root.join("alpha"), Path::new(""))
            .unwrap()
            .unwrap()
            .check(None, None)
            .is_err()
    );

    restore();
    let report = project.source_report().unwrap();
    assert_eq!(report["shots_checked"], 2);
    assert_eq!(report["source_warnings"], json!([]));
}

#[test]
fn tampered_lease_receipts_never_release_or_forge_ownership() {
    let tmp = tempfile::tempdir().unwrap();
    let project = Project::open(tmp.path()).unwrap();
    project.init(Timeline::default()).unwrap();
    let root = project.directory().to_path_buf();
    let lib = root.join("rig.blend");
    let (path, inputs) = make_shot(&root, "alpha", &lib, 1);
    save_shot(&path, Path::new(""), b"alpha", &inputs);
    let scene = Scene::open(&root.join("alpha"), Path::new(""))
        .unwrap()
        .unwrap();
    let (_report, lease) = scene.checkout("writer", None, false).unwrap();
    assert!(lease.is_some());
    let leases = root.join(".baku-edit/leases");
    let receipt = fs::read_dir(&leases)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| path.extension().is_some_and(|e| e == "json"))
        .expect("lease receipt");
    let pristine = fs::read(&receipt).unwrap();
    let mut doc: Value = serde_json::from_slice(&pristine).unwrap();
    doc["session_name"] = json!("forged");
    doc["pid"] = json!(0);
    doc["acquired_at_unix_ms"] = json!(0);
    fs::write(&receipt, serde_json::to_vec(&doc).unwrap()).unwrap();
    for tamper in [0, 1, 2] {
        match tamper {
            0 => {}
            1 => fs::write(&receipt, &pristine[..pristine.len() / 2]).unwrap(),
            _ => fs::remove_file(&receipt).unwrap(),
        }
        let err = Scene::open(&root.join("alpha"), Path::new(""))
            .unwrap()
            .unwrap()
            .checkout("other", None, false)
            .unwrap_err();
        assert!(err.downcast_ref::<ba_edit::lineage::CheckedOut>().is_some());
    }
    drop(lease);
    let (_report, next) = Scene::open(&root.join("alpha"), Path::new(""))
        .unwrap()
        .unwrap()
        .checkout("other", None, false)
        .unwrap();
    assert!(next.is_some());
}

#[test]
fn multi_step_lineage_dag_round_trips_and_reports_missing_parents() {
    let tmp = tempfile::tempdir().unwrap();
    let project = Project::open(tmp.path()).unwrap();
    project.init(Timeline::default()).unwrap();
    let root = project.directory().to_path_buf();
    let lib = root.join("rig.blend");
    let (_alpha, inputs_alpha) = make_shot(&root, "alpha", &lib, 1);
    let (beta, inputs_beta) = make_shot(&root, "beta", &lib, 9);
    let v0 = root.join("shots/alpha/v0.blend");
    let v1 = root.join("shots/alpha/v1.blend");
    let v2 = root.join("shots/alpha/v2.blend");
    save_shot(&v0, Path::new(""), b"alpha-v0", &inputs_alpha);
    save_shot(&v1, &v0, b"alpha-v1", &inputs_alpha);
    save_shot(&v2, &v1, b"alpha-v2", &inputs_alpha);
    save_shot(&beta, Path::new(""), b"beta-v0", &inputs_beta);

    let hash = |path: &Path| blake3::hash(&fs::read(path).unwrap()).to_hex().to_string();
    let (h1, h2) = (hash(&v1), hash(&v2));
    let report = project.source_report().unwrap();
    assert_eq!(report["shots_checked"], 2);
    assert_eq!(report["source_warnings"], json!([]));
    drop(project);
    let project = Project::open(tmp.path()).unwrap();
    assert_eq!(project.source_report().unwrap(), report);

    for old in [&v0, &v1] {
        let scene = Scene::find(old).unwrap().unwrap();
        let receipt = scene.check(None, Some(&inputs_alpha)).unwrap();
        assert_eq!(receipt["stale_scene"]["canonical"], json!(v2));
        assert!(receipt.get("source_warnings").is_none());
    }
    let switched = project
        .resolve_source("alpha", Some("shots/alpha/v1.blend"))
        .unwrap();
    assert_eq!(switched["canonical_path"], json!(v1));
    assert_eq!(switched["blake3"], h1);
    let active = Scene::open(&root.join("alpha"), Path::new(""))
        .unwrap()
        .unwrap();
    assert_eq!(active.path(), v1);
    assert!(
        active
            .check(None, Some(&inputs_alpha))
            .unwrap()
            .get("stale_scene")
            .is_none()
    );
    let stale_v2 = Scene::find(&v2)
        .unwrap()
        .unwrap()
        .check(None, Some(&inputs_alpha))
        .unwrap();
    assert_eq!(stale_v2["stale_scene"]["canonical"], json!(v1));
    let back = project
        .resolve_source("alpha", Some("shots/alpha/v2.blend"))
        .unwrap();
    assert_eq!(back["canonical_path"], json!(v2));
    assert_eq!(back["blake3"], h2);
    assert!(
        project
            .resolve_source("alpha", Some("shots/alpha/missing.blend"))
            .is_err()
    );

    // Missing parent library is reported for every dependent shot.
    fs::remove_file(&lib).unwrap();
    let report = project.source_report().unwrap();
    for shot in ["alpha", "beta"] {
        assert!(
            report["source_warnings"]
                .as_array()
                .unwrap()
                .iter()
                .any(|w| w["shot"] == shot && w["reason"] == "missing_library"),
            "{report:#}"
        );
    }
    let checked = Scene::find(&v2)
        .unwrap()
        .unwrap()
        .check(None, None)
        .unwrap();
    assert_eq!(checked["source_warnings"][0]["reason"], "missing_library");
    fs::write(&lib, [1, 0]).unwrap();
    assert_eq!(
        project.source_report().unwrap()["source_warnings"],
        json!([])
    );

    // Missing cache frame and missing cache directory keep distinct reasons.
    let cache = root.join("shots/alpha/blood");
    let frame_one = cache.join("frame_0001.bfluid");
    let saved = fs::read(&frame_one).unwrap();
    fs::remove_file(&frame_one).unwrap();
    let checked = Scene::open(&root.join("alpha"), Path::new(""))
        .unwrap()
        .unwrap()
        .check(None, Some(&inputs_alpha))
        .unwrap();
    let warning = checked["source_warnings"]
        .as_array()
        .unwrap()
        .iter()
        .find(|w| w["path"] == "shots/alpha/blood")
        .unwrap();
    assert_eq!(warning["reason"], "missing_bfluid_frames");
    assert_eq!(warning["first_missing"], "frame_0001.bfluid");
    fs::write(&frame_one, saved).unwrap();
    assert!(
        Scene::find(&v2)
            .unwrap()
            .unwrap()
            .check(None, None)
            .unwrap()
            .get("source_warnings")
            .is_none()
    );
    let frame_two = fs::read(cache.join("frame_0002.bfluid")).unwrap();
    fs::remove_dir_all(&cache).unwrap();
    let checked = Scene::open(&root.join("alpha"), Path::new(""))
        .unwrap()
        .unwrap()
        .check(None, Some(&inputs_alpha))
        .unwrap();
    let warning = checked["source_warnings"]
        .as_array()
        .unwrap()
        .iter()
        .find(|w| w["path"] == "shots/alpha/blood")
        .unwrap();
    assert_eq!(warning["reason"], "missing_bfluid_directory");
    fs::create_dir_all(&cache).unwrap();
    fs::write(cache.join("frame_0001.bfluid"), [1, 1]).unwrap();
    fs::write(cache.join("frame_0002.bfluid"), frame_two).unwrap();
    fs::write(cache.join("recipe.json"), br#"{"scenario":"blood_spray"}"#).unwrap();
    assert_eq!(
        project.source_report().unwrap()["source_warnings"],
        json!([])
    );

    // A missing canonical scene file invalidates both reports and opening.
    fs::remove_file(&v2).unwrap();
    assert!(
        project.source_report().unwrap()["source_warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w["shot"] == "alpha" && w["reason"] == "missing_or_changed_scene")
    );
    assert!(
        Scene::open(&root.join("alpha"), Path::new(""))
            .unwrap()
            .unwrap()
            .check(None, None)
            .is_err()
    );
    fs::write(&v2, b"alpha-v2").unwrap();
    assert_eq!(
        project.source_report().unwrap()["source_warnings"],
        json!([])
    );
}

fn bafr_exr(w: u32, h: u32, seed: f32) -> Vec<u8> {
    use ba_imaging::{ExrChannels, ExrCodec, ExrDepth, ExrOptions, ExrWindow, encode_exr_single};
    let px: Vec<[f32; 4]> = (0..h)
        .flat_map(|y| {
            (0..w).map(move |x| {
                [
                    (x as f32 / w as f32) * 2.0 + seed,
                    y as f32 / h as f32,
                    0.25,
                    1.0,
                ]
            })
        })
        .collect();
    encode_exr_single(
        &px,
        ExrOptions {
            depth: ExrDepth::Half,
            channels: ExrChannels::Rgba,
            codec: ExrCodec::Zip,
            window: ExrWindow::full(w, h),
        },
    )
    .unwrap()
}

#[test]
fn binary_lineage_receipts_reject_every_tamper_and_swap() {
    use ba_data_abi::frames::{FrameFormat, Frozen, KeyHasher, Store, binary, path_for, verify};
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("store");
    let store = Store::new(&root);
    let proof_with = |tag: &str| {
        let mut sh = KeyHasher::new("scene:test");
        sh.str(tag);
        let mut rh = KeyHasher::new("renderer:test");
        rh.str("cpu");
        Frozen::from_digests([8, 6], sh.finish_hex(), rh.finish_hex())
            .with_format(FrameFormat::OpenExr)
            .with_camera(Some("Cam".into()))
    };
    let proof = proof_with("shot-a");
    let render = |run: &[i32], dir: &Path| -> anyhow::Result<()> {
        for &f in run {
            fs::write(
                path_for(dir, f, FrameFormat::OpenExr),
                bafr_exr(8, 6, f as f32 * 0.25),
            )?;
        }
        Ok(())
    };
    let (manifest, _) = store
        .resolve(&proof, &[1, 2], 1, 10, None, &render)
        .unwrap();
    assert_eq!(manifest.frames.len(), 2);
    let r1 = manifest.frames[0].clone();
    let r2 = manifest.frames[1].clone();
    let expected1 = verify(&proof, 1, &bafr_exr(8, 6, 0.25)).unwrap();
    assert_eq!(r1, expected1);
    assert_eq!(r1.key, proof.frame_key(1).unwrap());

    let raw = binary::encode_receipt(&r1).unwrap();
    assert_eq!(raw.len(), binary::RECEIPT_BYTES);
    assert!(raw.starts_with(&binary::RECEIPT_MAGIC));
    assert_eq!(binary::decode_receipt(&raw).unwrap(), r1);
    for cut in 0..raw.len() {
        assert!(
            binary::decode_receipt(&raw[..cut]).is_err(),
            "receipt truncated at {cut}"
        );
    }
    let mut appended = raw.clone();
    appended.push(0);
    assert!(binary::decode_receipt(&appended).is_err());
    for pos in 0..raw.len() {
        for bit in 0..8 {
            let mut bad = raw.clone();
            bad[pos] ^= 1 << bit;
            if let Ok(decoded) = binary::decode_receipt(&bad) {
                assert_eq!(
                    binary::encode_receipt(&decoded).unwrap(),
                    bad,
                    "non-canonical receipt bit flip at {pos}:{bit}"
                );
                assert_ne!(binary::encode_receipt(&decoded).unwrap(), raw);
            }
        }
    }
    // Stored receipt file: one bit flipped in every semantic region must be
    // rejected, re-rendered and rewritten atomically.
    let receipt_path = root.join("frames").join(format!("{}.bfr", r1.key));
    let original = fs::read(&receipt_path).unwrap();
    assert_eq!(original, raw);
    for pos in [
        0usize, 8, 12, 13, 14, 15, 16, 20, 28, 60, 92, 124, 128, 132, 140,
    ] {
        let mut bad = original.clone();
        bad[pos] ^= 1;
        fs::write(&receipt_path, &bad).unwrap();
        let mut rendered = Vec::new();
        let (repaired_manifest, report) = store
            .resolve(&proof, &[1, 2], 1, 10, None, |run, stage| {
                rendered.extend_from_slice(run);
                render(run, stage)
            })
            .unwrap();
        assert_eq!(report.rejected, 1, "receipt bit at {pos} was trusted");
        assert_eq!(report.hit_verified, 1);
        assert_eq!(rendered, vec![1]);
        assert_eq!(repaired_manifest.frames, manifest.frames);
        assert_eq!(fs::read(&receipt_path).unwrap(), original);
    }
    for bad in [original[..original.len() - 1].to_vec(), {
        let mut extended = original.clone();
        extended.push(0);
        extended
    }] {
        fs::write(&receipt_path, &bad).unwrap();
        let (_, report) = store
            .resolve(&proof, &[1, 2], 1, 10, None, &render)
            .unwrap();
        assert_eq!(report.rejected, 1);
        assert_eq!(report.hit_verified, 1);
        assert_eq!(fs::read(&receipt_path).unwrap(), original);
    }
    // Swapping receipts between two frames of one run is rejected.
    let receipt2_path = root.join("frames").join(format!("{}.bfr", r2.key));
    let original2 = fs::read(&receipt2_path).unwrap();
    fs::write(&receipt_path, &original2).unwrap();
    let mut rendered = Vec::new();
    let (_, report) = store
        .resolve(&proof, &[1, 2], 1, 10, None, |run, stage| {
            rendered.extend_from_slice(run);
            render(run, stage)
        })
        .unwrap();
    assert_eq!(report.rejected, 1);
    assert_eq!(report.hit_verified, 1);
    assert_eq!(rendered, vec![1]);
    assert_eq!(fs::read(&receipt_path).unwrap(), original);
    assert_eq!(fs::read(&receipt2_path).unwrap(), original2);
    // Swapping a receipt from a different proof/run is rejected.
    let other_proof = proof_with("shot-b");
    let (other_manifest, _) = store
        .resolve(&other_proof, &[1], 1, 10, None, &render)
        .unwrap();
    let other_receipt_path = root
        .join("frames")
        .join(format!("{}.bfr", other_manifest.frames[0].key));
    let other_receipt = fs::read(&other_receipt_path).unwrap();
    assert_ne!(other_manifest.frames[0], r1);
    fs::write(&receipt_path, &other_receipt).unwrap();
    let (repaired, report) = store
        .resolve(&proof, &[1, 2], 1, 10, None, &render)
        .unwrap();
    assert_eq!(report.rejected, 1);
    assert_eq!(report.hit_verified, 1);
    assert_eq!(repaired.frames, manifest.frames);
    assert_eq!(fs::read(&receipt_path).unwrap(), original);
    assert_eq!(fs::read(&other_receipt_path).unwrap(), other_receipt);

    let mraw = binary::encode_manifest(&manifest).unwrap();
    assert!(mraw.starts_with(&binary::MANIFEST_MAGIC));
    let decoded = binary::decode_manifest(&mraw).unwrap();
    assert_eq!(decoded.frozen, manifest.frozen);
    assert_eq!(decoded.frames, manifest.frames);
    for cut in [0, 7, 8, 11, mraw.len() / 2, mraw.len() - 1] {
        assert!(binary::decode_manifest(&mraw[..cut]).is_err());
    }
    let mut appended = mraw.clone();
    appended.push(0);
    assert!(binary::decode_manifest(&appended).is_err());
    for pos in [0, 8, mraw.len() - binary::RECEIPT_BYTES, mraw.len() - 1] {
        let mut bad = mraw.clone();
        bad[pos] ^= 1;
        let changed = match binary::decode_manifest(&bad) {
            Ok(decoded) => decoded.frozen != manifest.frozen || decoded.frames != manifest.frames,
            Err(_) => true,
        };
        assert!(changed, "tampered manifest at {pos} accepted unchanged");
    }
}
