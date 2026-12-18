use anyhow::Result;
use ba_edit::{
    Project, Timeline,
    lineage::{Fluid, Inputs, Scene},
};
use serde_json::{Value, json};
use std::{fs, path::Path, time::Instant};

fn save(path: &Path, inputs: &Inputs) -> Result<Value> {
    let save = Scene::find(path)?
        .unwrap()
        .begin_save(Path::new(""), None)?;
    fs::create_dir_all(path.parent().unwrap())?;
    fs::write(path, b"scene")?;
    save.publish(inputs)
}

#[test]
fn sibling_sources_share_one_checkout_and_scoped_dependencies() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path().canonicalize()?;
    fs::create_dir(root.join("edit"))?;
    let project = Project::open(root.join("edit"))?;
    project.init(Timeline::default())?;
    let path = root.join("shots/s09b/floor.blend");
    let cache = root.join("assets/water");
    fs::create_dir_all(&cache)?;
    fs::write(cache.join("recipe.json"), br#"{"scenario":"blood_spray"}"#)?;
    let inputs = Inputs {
        caches: vec![Fluid {
            path: cache,
            spray: false,
            frames: vec![1],
        }],
        ..Default::default()
    };
    save(&path, &inputs)?;
    let scene = Scene::open(&root.join("edit/s09b"), Path::new(""))?.unwrap();
    assert_eq!(scene.path(), path);
    assert_eq!(
        project.resolve_source("s09b", None)?["canonical_path"],
        json!(path)
    );
    assert_eq!(project.source_report()?["shots_checked"], 1);
    assert!(scene.repair("assets/water", &inputs)?.is_some());
    let (_, lease) = scene.checkout("writer", None, false)?;
    let literal = Scene::find(&path)?.unwrap();
    let err = literal.checkout("other", None, false).unwrap_err();
    let owner = &err
        .downcast_ref::<ba_edit::lineage::CheckedOut>()
        .unwrap()
        .0;
    assert_eq!(owner["session_name"], "writer");
    assert_eq!(owner["pid"], std::process::id());
    assert!(literal.checkout("reader", None, true)?.1.is_none());
    assert!(
        Scene::find(&path)?
            .unwrap()
            .begin_save(&path, None)
            .is_err()
    );
    let old = root.join("shots/s09b/old.blend");
    fs::write(&old, "earlier")?;
    let (report, comparison) = Scene::find(&old)?.unwrap().checkout("other", None, false)?;
    assert!(comparison.is_none());
    assert_eq!(report["stale_scene"]["canonical"], json!(path));
    drop(lease);
    assert!(literal.checkout("other", None, false)?.1.is_some());
    assert!(Scene::find(&path)?.unwrap().begin_save(&old, None).is_err());
    assert!(Scene::find(&root.join("scratch.blend"))?.is_none());
    Ok(())
}

#[cfg(unix)]
#[test]
fn nested_edit_discovery_never_follows_aliases() -> Result<()> {
    use std::os::unix::fs::symlink;
    let root = tempfile::tempdir()?;
    let outside = tempfile::tempdir()?;
    Project::open(outside.path())?.init(Timeline::default())?;
    let path = root.path().join("shots/s/main.blend");
    let edit = root.path().join("edit");
    symlink(outside.path(), &edit)?;
    assert!(Scene::find(&path).is_err());
    fs::remove_file(&edit)?;
    fs::create_dir(&edit)?;
    symlink(
        outside.path().join("project.json"),
        edit.join("project.json"),
    )?;
    assert!(Scene::find(&path).is_err());
    fs::remove_file(edit.join("project.json"))?;
    Project::open(&edit)?.init(Timeline::default())?;
    assert!(Scene::find(&root.path().join("shots/s/../../else.blend")).is_err());
    symlink(outside.path(), root.path().join("shots"))?;
    assert!(Scene::find(&path).is_err());
    fs::remove_file(root.path().join("shots"))?;
    save(&path, &Inputs::default())?;
    let alias = tempfile::tempdir()?;
    let link = alias.path().join("outside.blend");
    symlink(&path, &link)?;
    let owner = Scene::find(&path)?
        .unwrap()
        .checkout("owner", None, false)?;
    assert!(
        Scene::find(&link)?
            .unwrap()
            .checkout("other", None, false)
            .is_err()
    );
    drop(owner);
    Ok(())
}

#[test]
fn concurrent_saves_and_rollback() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let p = Project::open(temp.path())?;
    p.init(Timeline::default())?;
    let root = p.directory();
    let head = fs::read(root.join("project.json"))?;
    std::thread::scope(|scope| {
        for n in 0..12 {
            scope.spawn(move || {
                save(
                    &root.join(format!("shots/s{n}/one.blend")),
                    &Inputs::default(),
                )
                .unwrap()
            });
        }
    });
    assert_eq!(p.source_report()?["shots_checked"], 12);
    let old = root.join("shots/s1/one.blend");
    let new = root.join("shots/s1/two.blend");
    assert!(
        Scene::find(&new)?
            .unwrap()
            .begin_save(Path::new(""), None)
            .is_err()
    );
    let update = Scene::find(&new)?.unwrap().begin_save(&old, None)?;
    fs::write(&new, "new")?;
    update.publish(&Inputs::default())?;
    let literal = Scene::find(&old)?.unwrap();
    assert_eq!(
        literal.check(None, None)?["stale_scene"]["canonical"],
        json!(new)
    );
    assert!(Scene::find(&new)?.unwrap().begin_save(&old, None).is_err());
    assert!(
        Scene::find(&new)?
            .unwrap()
            .begin_save(&new, Some("outdated"))
            .is_err()
    );
    assert!(p.resolve_source("s1", Some("shots/s2/one.blend")).is_err());
    let checkout = Scene::find(&new)?
        .unwrap()
        .checkout("author", None, false)?;
    assert!(
        p.resolve_source("s1", Some("shots/s1/one.blend"))
            .unwrap_err()
            .is::<ba_edit::lineage::CheckedOut>()
    );
    drop(checkout);
    assert_eq!(
        p.resolve_source("s1", Some("shots/s1/one.blend"))?["canonical_path"],
        json!(old)
    );
    assert_eq!(fs::read(root.join("project.json"))?, head);
    fs::write(&old, b"drift")?;
    assert!(
        Scene::open(&root.join("s1"), Path::new(""))?
            .unwrap()
            .check(None, None)
            .is_err()
    );
    Ok(())
}

#[test]
fn policy_is_local_and_does_not_change_revision_authority() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let p = Project::open(temp.path())?;
    p.init(Timeline::default())?;
    let root = p.directory();
    let file = root.join("project.json");
    let mut doc: Value = serde_json::from_slice(&fs::read(&file)?)?;
    doc["canonical_lock"] = json!(true);
    fs::write(&file, serde_json::to_vec(&doc)?)?;
    p.snapshot_save(0, "op", "draft")?;
    assert_eq!(p.summary()?.revision, 1);
    assert!(
        Scene::find(&root.join("shots/s1/main.blend"))?
            .unwrap()
            .strict
    );
    assert!(Scene::find(&root.join("scratch/s10.blend"))?.is_none());
    assert!(Scene::find(&root.join("shots/s1/../s2/esc.blend")).is_err());
    Ok(())
}

#[cfg(unix)]
#[test]
fn rejects_aliases_for_scenes_metadata_and_frames() -> Result<()> {
    use std::os::unix::fs::symlink;
    let temp = tempfile::tempdir()?;
    let outside = tempfile::tempdir()?;
    let p = Project::open(temp.path())?;
    p.init(Timeline::default())?;
    let root = p.directory();
    let folder = root.join("shots/s9");
    fs::create_dir_all(&folder)?;
    let alias = outside.path().join("project");
    symlink(root, &alias)?;
    fs::write(root.join("library.blend"), "rig")?;
    let via_alias = Inputs {
        libraries: vec![alias.join("library.blend")],
        ..Default::default()
    };
    save(&root.join("shots/s8/scene.blend"), &via_alias)?;
    assert_eq!(p.source_report()?["source_warnings"], json!([]));
    symlink(outside.path(), folder.join("alias"))?;
    assert!(Scene::find(&folder.join("alias/main.blend")).is_err());
    let inputs = Inputs {
        libraries: vec![],
        caches: vec![Fluid {
            path: folder.clone(),
            spray: false,
            frames: vec![1, 2],
        }],
    };
    fs::write(folder.join("frame_0001.bfluid"), "baked")?;
    fs::write(outside.path().join("external"), "baked")?;
    symlink(
        outside.path().join("external"),
        folder.join("frame_0002.bfluid"),
    )?;
    let receipt = save(&folder.join("main.blend"), &inputs)?;
    assert_eq!(
        receipt["source_warnings"][0]["reason"],
        "missing_bfluid_frames"
    );
    fs::remove_file(root.join(".baku-edit/lineage.json"))?;
    symlink(
        outside.path().join("missing"),
        root.join(".baku-edit/lineage.json"),
    )?;
    assert!(p.source_report().is_err());
    assert!(save(&folder.join("new.blend"), &inputs).is_err());
    assert!(!outside.path().join("missing").exists());
    Ok(())
}

#[test]
fn fifty_shots() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let p = Project::open(temp.path())?;
    p.init(Timeline::default())?;
    let root = p.directory();
    let rig = root.join("rig.blend");
    fs::write(&rig, [0; 65536])?;
    for n in 0..50 {
        let folder = root.join(format!("shots/s{n}"));
        fs::create_dir_all(&folder)?;
        for i in 1..=3 {
            fs::write(folder.join(format!("frame_{i:04}.bfluid")), [1; 4096])?;
        }
        let inputs = Inputs {
            libraries: vec![rig.clone()],
            caches: vec![Fluid {
                path: folder.clone(),
                spray: false,
                frames: vec![1, 2, 3],
            }],
        };
        let path = folder.join("scene.blend");
        let save = Scene::find(&path)?
            .unwrap()
            .begin_save(Path::new(""), None)?;
        fs::write(path, vec![42; 450000])?;
        save.publish(&inputs)?;
    }
    let mut times = Vec::new();
    for _ in 0..21 {
        let start = Instant::now();
        let report = ba_edit::request(root, json!({"action":"verify"}))?;
        times.push(start.elapsed());
        assert_eq!(report["shots_checked"], 50);
        assert_eq!(report["source_warnings"], json!([]));
    }
    times.sort();
    eprintln!(
        "50 shots, 250 files: median {:?}, p95 {:?}",
        times[10], times[19]
    );
    Ok(())
}

#[test]
fn only_pinned_output_free_recipes_can_repair_missing_caches() -> Result<()> {
    use ba_edit::lineage::safe_recipe;
    let tmp = tempfile::tempdir()?;
    let p = Project::open(tmp.path())?;
    p.init(Timeline::default())?;
    let root = p.directory();
    let dir = root.join("shots/s12/blood");
    fs::create_dir_all(&dir)?;
    let path = root.join("shots/s12/flip.blend");
    let inputs = Inputs {
        caches: vec![Fluid {
            path: dir.clone(),
            spray: false,
            frames: vec![7, 2],
        }],
        ..Default::default()
    };
    let recipe = json!({"scenario":"blood_spray","preset":"blood"});
    assert!(safe_recipe(&recipe));
    for bad in [
        json!({}),
        json!({"preset":"blood","vdb_dir":"outside"}),
        json!({"scenario":"blood_spray","wetting":{"bake_uv":{"out_dir":"../escape"}}}),
        json!({"preset":"../../bad"}),
    ] {
        assert!(!safe_recipe(&bad));
    }
    fs::write(dir.join("recipe.json"), serde_json::to_vec(&recipe)?)?;
    save(&path, &inputs)?;
    let scene = Scene::find(&path)?.unwrap();
    fs::remove_dir_all(&dir)?;
    let repair = scene.repair("shots/s12/blood", &inputs)?.unwrap();
    assert_eq!(repair.config(), &recipe);
    assert_eq!(repair.end, 7);
    drop(repair);
    // The solver's alternate name, large enough to use the external pin.
    fs::create_dir(&dir)?;
    let mut bytes = serde_json::to_vec(&recipe)?;
    bytes.resize((1 << 20) + 1, b' ');
    fs::write(dir.join("baku.recipe.json"), &bytes)?;
    Scene::find(&path)?
        .unwrap()
        .begin_save(&path, None)?
        .publish(&inputs)?;
    fs::remove_dir_all(&dir)?;
    assert_eq!(
        scene.repair("shots/s12/blood", &inputs)?.unwrap().config(),
        &recipe
    );
    let pin = root.join(format!(".baku-edit/recipe-{}.json", blake3::hash(&bytes)));
    fs::write(&pin, br#"{"scenario":"changed"}"#)?;
    assert!(scene.repair("shots/s12/blood", &inputs).is_err());
    fs::write(pin, bytes)?;
    #[cfg(unix)]
    {
        let outside = tempfile::tempdir()?;
        std::os::unix::fs::symlink(outside.path(), &dir)?;
        assert!(scene.repair("shots/s12/blood", &inputs).is_err());
        assert_eq!(fs::read_dir(outside.path())?.count(), 0);
    }
    Ok(())
}

#[test]
fn replacing_a_take_does_not_authorize_overwriting_it() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let p = Project::open(tmp.path())?;
    p.init(Timeline::default())?;
    let dir = p.directory().join("shots/beat/cache");
    fs::create_dir_all(&dir)?;
    let manifest = dir.join("sequence.json");
    fs::write(
        &manifest,
        br#"{"sequence":{"frame_start":1,"frame_end":1}}"#,
    )?;
    fs::write(dir.join("recipe.json"), br#"{"scenario":"blood_spray"}"#)?;
    fs::write(dir.join("frame_0001.bfluid"), "first")?;
    let path = p.directory().join("shots/beat/main.blend");
    let inputs = Inputs {
        caches: vec![Fluid {
            path: dir.clone(),
            spray: false,
            frames: vec![1],
        }],
        ..Default::default()
    };
    save(&path, &inputs)?;
    fs::write(dir.join("frame_0001.bfluid"), "next")?;
    fs::write(
        &manifest,
        br#"{"sequence":{"frame_start":1,"frame_end":1,"recipe":"new"}}"#,
    )?;
    let scene = Scene::find(&path)?.unwrap();
    let report = scene.check(None, Some(&inputs))?;
    assert_eq!(
        report["source_warnings"][0]["reason"],
        "changed_bfluid_cache"
    );
    assert_eq!(report["source_warnings"][0]["auto_bake"], false);
    assert!(scene.repair("shots/beat/cache", &inputs)?.is_none());
    scene.begin_save(&path, None)?.publish(&inputs)?;
    assert_eq!(p.source_report()?["source_warnings"], json!([]));
    Ok(())
}

#[test]
fn stale_master_requires_new_load_and_cannot_be_promoted_by_a_late_render() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let p = Project::open(temp.path())?;
    p.init(Timeline::default())?;
    let shot = p.directory().join("shots/s01/shot.blend");
    let hero = p.directory().join("hero.blend");
    let inputs = Inputs {
        libraries: vec![hero.clone()],
        ..Default::default()
    };
    let receipt = |bytes: &[u8]| {
        [(hero.clone(), Some(blake3::hash(bytes).to_hex().to_string()))]
            .into_iter()
            .collect()
    };
    fs::write(&hero, b"v1")?;
    let saved = save(&shot, &inputs)?;
    let hash = saved["blake3"].as_str().unwrap();
    let scene = Scene::find(&shot)?.unwrap();
    fs::write(&hero, b"v2")?;
    assert_eq!(
        p.source_report()?["source_warnings"][0]["reason"],
        "changed_library"
    );
    assert_eq!(
        scene.check_render(Some(hash), &inputs, &receipt(b"v1"))?["source_warnings"][0]["reason"],
        "changed_library"
    );
    assert!(
        scene
            .check_render(Some(hash), &inputs, &receipt(b"v2"))?
            .get("source_warnings")
            .is_none()
    );
    // A preview or an overlapping design tweak cannot certify the previous sequence.
    scene.rendered(&inputs, hash)?;
    fs::write(&hero, b"v3")?;
    assert!(
        scene
            .refresh_libraries(&inputs, hash, &receipt(b"v2"))
            .is_err()
    );
    assert_eq!(
        p.source_report()?["source_warnings"][0]["reason"],
        "changed_library"
    );
    scene.refresh_libraries(&inputs, hash, &receipt(b"v3"))?;
    assert_eq!(p.source_report()?["source_warnings"], json!([]));
    assert_eq!(fs::read(&shot)?, b"scene");
    fs::remove_file(&hero)?;
    assert_eq!(
        p.source_report()?["source_warnings"][0]["reason"],
        "missing_library"
    );
    Ok(())
}
