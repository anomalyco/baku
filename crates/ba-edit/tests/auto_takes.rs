use anyhow::Result;
use ba_edit::{Blob, Project, Source, Timeline, discover_takes, register_render, request};
use image::{Rgb, RgbImage};
use serde_json::{Value, json};
use std::{fs, path::Path};

fn fixture() -> Result<(tempfile::TempDir, Project)> {
    let tmp = tempfile::tempdir()?;
    let p = Project::open(tmp.path())?;
    p.init(Timeline {
        canvas: [16, 16],
        ..Default::default()
    })?;
    Ok((tmp, p))
}

fn apply(p: &Project, ops: Value) -> Result<Value> {
    let rev = p.summary()?.revision;
    request(
        p.directory(),
        json!({"action":"apply","id":format!("edit{rev}"),"rev":rev,"args":{"ops":ops}}),
    )
}

fn image(path: &Path, red: u8) -> Result<()> {
    fs::create_dir_all(path.parent().unwrap())?;
    RgbImage::from_pixel(16, 16, Rgb([red, 0, 0])).save(path)?;
    Ok(())
}

#[test]
fn renders_version_changes_and_keep_the_original_bytes() -> Result<()> {
    let (_tmp, p) = fixture()?;
    let dir = p.directory().join("shots/s/frames/light");
    let f = dir.join("frame_0001.png");
    image(&f, 20)?;
    let first = register_render(&dir, &[1]).unwrap();
    assert_eq!(first["active_pick"], "light");
    let old = fs::read(&f)?;
    image(&f, 100)?;
    for _ in 0..2 {
        let r = register_render(&dir, &[1]).unwrap();
        assert_eq!(r["active_pick"], "light");
        assert_eq!(r["take"], "light~2");
    }
    image(&dir.join("frame_0002.png"), 200)?;
    assert_eq!(register_render(&dir, &[1, 2]).unwrap()["take"], "light~3");
    let t = p.snapshot()?;
    assert_eq!(t.revision, 3);
    let frame = &p.take_frames(&t.shots["s"].takes["light"], [1, 2])?[0];
    assert_eq!(old, fs::read(p.check_blob(&frame.blob)?)?);
    let sync = || {
        request(
            p.directory(),
            json!({"action":"sync","args":{"pick_latest":true}}),
        )
    };
    assert_eq!(sync()?["picked"], 1);
    assert_eq!(p.snapshot()?.shots["s"].pick, "light~3");
    assert_eq!(sync()?["changes"], 0);
    let still = p.directory().join("delivery/s/camera/image.jpg");
    image(&still, 90)?;
    assert_eq!(register_render(&still, &[]).unwrap()["take"], "camera");
    assert!(register_render(&dir, &[1, 3]).is_none());
    Ok(())
}

#[test]
fn probe_and_pick_with_handles_holds_and_incomplete_renders() -> Result<()> {
    let (_tmp, p) = fixture()?;
    let dir = p.directory().join("shots/s/frames");
    for i in 101..104 {
        image(&dir.join(format!("clean/pass.{i:06}.jpg")), i as u8)?;
    }
    apply(
        &p,
        json!([
            {"op":"take.pick","shot":"s","take":"clean"},
            {"op":"clip.set","clip":{"id":"c","shot":"s","at":[0,3],"source_in":101}}
        ]),
    )?;
    assert_eq!(
        p.snapshot()?.shots["s"].takes["clean"].available,
        [101, 104]
    );
    image(&dir.join("wip/pass.0101.png"), 15)?;
    image(&dir.join("alt/still.png"), 66)?;
    assert_eq!(discover_takes(p.directory(), &p.snapshot()?)?.len(), 3);
    let view = request(p.directory(), json!({"action":"get"}))?;
    assert_eq!(view["shots"]["s"]["unregistered"]["wip"]["complete"], false);
    assert_eq!(view["shots"]["s"]["unregistered"]["alt"]["frames"], 1);
    let sync = || request(p.directory(), json!({"action":"sync"}));
    assert_eq!(sync()?["registered"], 1);
    assert_eq!(sync()?["changes"], 0);
    assert_eq!(p.snapshot()?.shots["s"].pick, "clean");
    apply(&p, json!([{"op":"take.pick","shot":"s","take":"alt"}]))?;
    let t = p.snapshot()?;
    let frames = p.take_frames(&t.shots["s"].takes["alt"], [101, 104])?;
    assert_eq!(frames[0].blob, frames[2].blob);
    assert!(!t.shots["s"].takes.contains_key("wip"));
    Ok(())
}

#[test]
fn image_bin_replacement_is_local_to_the_selected_cut() -> Result<()> {
    let (_tmp, p) = fixture()?;
    let file = p.directory().join("art.png");
    image(&file, 10)?;
    let set = json!({"op":"media.set","id":"art","kind":"image","path":"art.png"});
    apply(
        &p,
        json!([set,
            {"op":"take.add","shot":"s","take":"v1","media":{"available":[0,5],"source":{"kind":"image","media":"art"}}},
            {"op":"timeline.add","id":"alt","copy_from":"main"}
        ]),
    )?;
    let old = p.snapshot()?.shots["s"].takes["v1"].digest()?;
    image(&file, 123)?;
    apply(&p, json!([set, set]))?;
    let t = p.snapshot()?;
    assert_eq!(t.shots["s"].takes.len(), 2);
    assert_eq!(t.shots["s"].pick, "v2");
    assert_eq!(p.timeline("alt")?.shots["s"].pick, "v1");
    assert_eq!(t.shots["s"].takes["v1"].digest()?, old);
    assert_ne!(t.shots["s"].takes["v2"].digest()?, old);
    Ok(())
}

#[cfg(unix)]
#[test]
fn escaping_symlinks_are_not_discovered_picked_or_registered() -> Result<()> {
    use std::os::unix::fs::symlink;
    let (_tmp, p) = fixture()?;
    let outside = tempfile::tempdir()?;
    let dir = p.directory().join("shots/s/frames");
    image(&dir.join("ok/frame_0001.png"), 3)?;
    register_render(&dir.join("ok"), &[1]).unwrap();
    let real = outside.path().join("frame_0001.png");
    image(&real, 77)?;
    symlink(outside.path(), dir.join("linked"))?;
    fs::create_dir(dir.join("bad"))?;
    symlink(&real, dir.join("bad/frame_0001.png"))?;
    for name in ["linked", "bad", "../frames/ok"] {
        assert!(register_render(&dir.join(name), &[1]).is_none());
        assert!(apply(&p, json!([{"op":"take.pick","shot":"s","take":name}])).is_err());
    }
    assert_eq!(discover_takes(p.directory(), &p.snapshot()?)?.len(), 1);
    assert_eq!(p.summary()?.revision, 1);
    Ok(())
}

#[test]
fn sync_handles_new_shots_and_skips_inflight_deliveries() -> Result<()> {
    let (_tmp, p) = fixture()?;
    let path = p.directory().join("shots/new/frames/alt");
    image(&path.join("frame_0001.png"), 3)?;
    let guard = ba_edit::render_lock(&path).unwrap();
    let sync = || request(p.directory(), json!({"action":"sync"}));
    assert_eq!(sync()?["changes"], 0);
    assert!(apply(&p, json!([{"op":"take.pick","shot":"new","take":"alt"}])).is_err());
    drop(guard);
    assert_eq!(sync()?["registered"], 1);
    assert_eq!(sync()?["changes"], 0);
    let second = p.directory().join("shots/new/frames/second");
    image(&second.join("frame_0001.png"), 4)?;
    let later = std::time::SystemTime::now() + std::time::Duration::from_secs(4);
    fs::File::options()
        .write(true)
        .open(second.join("frame_0001.png"))?
        .set_modified(later)?;
    let latest = || {
        request(
            p.directory(),
            json!({"action":"sync","args":{"pick_latest":true}}),
        )
    };
    assert_eq!(latest()?["picked"], 1);
    assert_eq!(latest()?["changes"], 0);
    assert_eq!(p.snapshot()?.shots["new"].pick, "second");
    Ok(())
}

#[test]
fn switch_rebases_only_incompatible_source_origins() -> Result<()> {
    let (_tmp, p) = fixture()?;
    apply(
        &p,
        json!([
            {"op":"take.add","shot":"s","take":"board","media":{"available":[0,3],"source":{"kind":"solid","rgb":[0,0,0]}}},
            {"op":"clip.set","clip":{"id":"c","shot":"s","at":[0,3],"ramp":[[0,0],[3,3]]}}
        ]),
    )?;
    for i in 1..4 {
        image(
            &p.directory()
                .join(format!("shots/s/frames/new/a{i:04}.png")),
            i,
        )?;
    }
    for (take, start) in [("new", 1), ("board", 0)] {
        apply(&p, json!([{"op":"take.pick","shot":"s","take":take}]))?;
        let t = p.snapshot()?;
        assert_eq!(t.clips[0].source_in, start);
        assert_eq!(t.clips[0].ramp, [[0, start], [3, start + 3]]);
    }
    Ok(())
}

#[test]
fn short_prefix_never_erases_a_trim() -> Result<()> {
    let (_tmp, p) = fixture()?;
    apply(
        &p,
        json!([
            {"op":"take.add","shot":"s","take":"v1","media":{"available":[1,101],"source":{"kind":"solid","rgb":[0,0,0]}}},
            {"op":"clip.set","clip":{"id":"c","shot":"s","at":[0,20],"source_in":40}}
        ]),
    )?;
    let wip = p.directory().join("shots/s/frames/wip");
    for i in 1..=20 {
        image(&wip.join(format!("frame_{i:04}.png")), i)?;
    }
    let disk = discover_takes(p.directory(), &p.snapshot()?)?;
    assert_eq!(disk.len(), 1);
    assert!(!disk[0].complete);
    assert_eq!(
        request(
            p.directory(),
            json!({"action":"sync","args":{"pick_latest":true}})
        )?["changes"],
        0
    );
    assert!(apply(&p, json!([{"op":"take.pick","shot":"s","take":"wip"}])).is_err());
    assert_eq!(p.snapshot()?.clips[0].source_in, 40);
    assert_eq!(p.summary()?.revision, 1);
    Ok(())
}

#[test]
fn sibling_stills_and_directories_sync_together() -> Result<()> {
    let (_tmp, p) = fixture()?;
    let root = p.directory().join("shots/s");
    for i in 0..8 {
        image(&root.join(format!("frames/still{i}.png")), i)?;
    }
    image(&root.join("direct/frame_0001.png"), 55)?;
    image(&root.join("other/frame_0001.png"), 78)?;
    image(&root.join("frames/other/frame_0001.png"), 90)?;
    let disk = discover_takes(p.directory(), &p.snapshot()?)?;
    assert_eq!(disk.len(), 10);
    assert_eq!(
        disk.iter().find(|d| d.take == "other").unwrap().path,
        "shots/s/frames/other"
    );
    let sync = || request(p.directory(), json!({"action":"sync"}));
    assert_eq!(sync()?["registered"], 10);
    assert_eq!(sync()?["changes"], 0);
    apply(&p, json!([{"op":"take.pick","shot":"s","take":"other"}]))?;
    let later = std::time::SystemTime::now() + std::time::Duration::from_secs(10);
    fs::File::options()
        .write(true)
        .open(root.join("direct/frame_0001.png"))?
        .set_modified(later)?;
    request(
        p.directory(),
        json!({"action":"sync","args":{"pick_latest":true}}),
    )?;
    assert_eq!(p.snapshot()?.shots["s"].pick, "direct");
    Ok(())
}

#[test]
fn registered_movie_discovery_uses_its_sealed_length_without_decoding() -> Result<()> {
    let (_tmp, p) = fixture()?;
    apply(
        &p,
        json!([
            {"op":"take.add","shot":"s","take":"clip","media":{"available":[0,90],"source":{"kind":"solid","rgb":[0,0,0]}}},
            {"op":"clip.set","clip":{"id":"c","shot":"s","at":[0,20],"source_in":40}}
        ]),
    )?;
    let dir = p.directory().join("shots/s/frames");
    fs::create_dir_all(&dir)?;
    fs::write(dir.join("clip.mov"), b"unavailable codec")?;
    let disk = discover_takes(p.directory(), &p.snapshot()?)?;
    assert_eq!(disk.len(), 1);
    assert_eq!(disk[0].available, [0, 90]);
    assert_eq!(
        request(p.directory(), json!({"action":"sync"}))?["changes"],
        0
    );
    Ok(())
}

#[test]
fn resolved_remote_picks_cannot_implicitly_import_local_files() -> Result<()> {
    let (_tmp, p) = fixture()?;
    image(&p.directory().join("shots/s/frames/alt/frame_0001.png"), 5)?;
    let op = ba_edit::Op::Pick {
        shot: "s".into(),
        take: "alt".into(),
    };
    let remote = p.clone().for_remote()?;
    assert!(
        remote
            .apply_resolved(0, "remote", b"pick", vec![op.clone()], || true)
            .is_err()
    );
    assert_eq!(p.summary()?.revision, 0);
    p.apply(0, "local", vec![op.clone()])?;
    remote.apply_resolved(1, "published", b"pick", vec![op], || true)?;
    assert_eq!(p.snapshot()?.shots["s"].pick, "alt");
    Ok(())
}

fn raster_page(p: &Project, index: &str) -> Result<Vec<Blob>> {
    Ok(serde_json::from_slice(&fs::read(
        p.directory().join(format!("history/rasters/{index}.json")),
    )?)?)
}

fn exr(path: &Path, value: f32) -> Result<()> {
    fs::create_dir_all(path.parent().unwrap())?;
    image::Rgba32FImage::from_pixel(16, 16, image::Rgba([value, 0.25, 0.5, 1.])).save(path)?;
    Ok(())
}

#[test]
fn webp_stills_and_numbered_sequences_are_pinned_losslessly() -> Result<()> {
    let (_tmp, p) = fixture()?;
    let seq = p.directory().join("shots/s/frames/wipe");
    for i in 1..=2 {
        image(&seq.join(format!("frame_{i:04}.webp")), 40 * i as u8)?;
    }
    let still = p.directory().join("shots/s/frames/camera/image.webp");
    image(&still, 90)?;
    assert_eq!(register_render(&still, &[]).unwrap()["take"], "camera");
    assert_eq!(
        request(p.directory(), json!({"action":"sync"}))?["registered"],
        1
    );
    let t = p.snapshot()?;
    let Source::RasterReel { index } = &t.shots["s"].takes["wipe"].source else {
        panic!("webp sequence must be a raster");
    };
    let blobs = raster_page(&p, index)?;
    assert_eq!(blobs.len(), 2);
    for i in 1..=2 {
        let stored = fs::read(p.directory().join(&blobs[i - 1].path))?;
        assert_eq!(stored, fs::read(seq.join(format!("frame_{i:04}.webp")))?);
    }
    let Source::RasterReel { index } = &t.shots["s"].takes["camera"].source else {
        panic!("webp still must be a raster");
    };
    let blobs = raster_page(&p, index)?;
    assert_eq!(blobs.len(), 1);
    assert_eq!(
        fs::read(p.directory().join(&blobs[0].path))?,
        fs::read(&still)?
    );
    Ok(())
}

#[test]
fn exr_disk_takes_preserve_unconverted_bytes() -> Result<()> {
    let (_tmp, p) = fixture()?;
    let seq = p.directory().join("shots/s/frames/light");
    for i in -2..2 {
        exr(
            &seq.join(format!("frame_{i:04}.exr")),
            0.25 * (i + 2) as f32,
        )?;
    }
    let still = p.directory().join("shots/s/frames/plate/lightStill.exr");
    exr(&still, 0.4)?;
    assert_eq!(
        request(p.directory(), json!({"action":"sync"}))?["registered"],
        2
    );
    let t = p.snapshot()?;
    let Source::RasterReel { index } = &t.shots["s"].takes["light"].source else {
        panic!("exr sequence must be a raster");
    };
    let blobs = raster_page(&p, index)?;
    assert_eq!(t.shots["s"].takes["light"].available, [-2, 2]);
    assert_eq!(blobs.len(), 4);
    for (i, blob) in (-2..2).zip(&blobs) {
        let original = seq.join(format!("frame_{i:04}.exr"));
        assert_eq!(
            fs::read(p.directory().join(&blob.path))?,
            fs::read(original)?
        );
    }
    let Source::RasterReel { index } = &t.shots["s"].takes["plate"].source else {
        panic!("exr still must be a raster");
    };
    let blobs = raster_page(&p, index)?;
    assert_eq!(blobs.len(), 1);
    assert_eq!(
        fs::read(p.directory().join(&blobs[0].path))?,
        fs::read(&still)?
    );
    Ok(())
}

#[test]
fn raster_index_is_validated_and_source_swaps_rejected() -> Result<()> {
    let (_tmp, p) = fixture()?;
    image(&p.directory().join("a.webp"), 30)?;
    image(&p.directory().join("b.webp"), 200)?;
    apply(
        &p,
        json!([{"op":"take.add","shot":"s","take":"a","media":{
            "available":[0,5],
            "source":{"kind":"raster","path":"a.webp","first":0}
        }}]),
    )?;
    let t = p.snapshot()?;
    let Source::RasterReel { index } = &t.shots["s"].takes["a"].source else {
        panic!("expected raster");
    };
    let blobs = raster_page(&p, index)?;
    assert_eq!(blobs.len(), 1);
    for bad in [
        json!({"op":"take.add","shot":"s","take":"bad","media":{
            "available":[0,1],
            "source":{"kind":"raster","path":"b.webp","index":index}
        }}),
        json!({"op":"take.add","shot":"s","take":"bad","media":{
            "available":[0,1],
            "source":{"kind":"raster_reel","index":"0".repeat(64)}
        }}),
        json!({"op":"take.add","shot":"s","take":"bad","media":{
            "available":[0,1],
            "source":{"kind":"raster","path":"../b.webp"}
        }}),
    ] {
        assert!(apply(&p, json!([bad])).is_err());
    }
    assert_eq!(p.snapshot()?.revision, 1);
    Ok(())
}

#[test]
fn degraded_delivery_cannot_be_picked_by_sync() -> Result<()> {
    let (_tmp, p) = fixture()?;
    let dir = p.directory().join("shots/hero/frames/stage");
    image(&dir.join("frame_0001.png"), 127)?;
    ba_edit::mark_delivery(&dir, true)?;
    let sync = || {
        request(
            p.directory(),
            json!({"action":"sync","args":{"pick_latest":true}}),
        )
    };
    assert_eq!(sync()?["registered"], 0);
    assert!(!p.snapshot()?.shots.contains_key("hero"));
    ba_edit::mark_delivery(&dir, false)?;
    assert_eq!(sync()?["registered"], 1);
    Ok(())
}
