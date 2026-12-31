//! Project revision authority: compare-and-swap, idempotency, crash recovery,
//! immutable notes, viewport cursors and the on-disk contract.
use ba_edit::{Item, Op, Project, Timeline};
use serde_json::{Value, json};
use std::fs;
use std::sync::{Arc, Barrier};
use std::thread;
use tempfile::TempDir;

fn fixture() -> Value {
    json!({"schema":"baku.edit/1","rate":[24,1],"canvas":[1920,1080],
        "shots":{"s":{"pick":"a","takes":{
            "a":{"available":[-2,60],"source":{"kind":"solid","rgb":[0,0,0]}},
            "b":{"available":[-2,60],"source":{"kind":"solid","rgb":[255,255,255]}}}}},
        "clips":[{"id":"c1","shot":"s","at":[0,24]},{"id":"c2","shot":"s","at":[24,48]}]})
}

fn timeline() -> Timeline {
    serde_json::from_value(fixture()).unwrap()
}

fn op(v: Value) -> Op {
    serde_json::from_value(v).unwrap()
}

fn pick(t: &str) -> Vec<Op> {
    vec![op(json!({"op":"take.pick","shot":"s","take":t}))]
}

fn doc(d: &TempDir) -> Vec<u8> {
    fs::read(d.path().join("project.json")).unwrap()
}

fn open() -> (TempDir, Project) {
    let d = tempfile::tempdir().unwrap();
    let p = Project::open(d.path()).unwrap();
    (d, p)
}

fn init() -> (TempDir, Project) {
    let (d, p) = open();
    p.init(timeline()).unwrap();
    (d, p)
}

fn chapter(f: u32) -> Vec<Op> {
    vec![op(
        json!({"op":"chapter.set","chapters":[{"id":"c","at":[0,24],"contract_frames":f}]}),
    )]
}

#[test]
fn competing_writers_commit_exactly_one_pick() {
    let (d, p) = init();
    let b = Arc::new(Barrier::new(4));
    let hs: Vec<_> = (0..4)
        .map(|i| {
            let (path, b) = (d.path().to_path_buf(), b.clone());
            thread::spawn(move || {
                let p = Project::open(path).unwrap();
                b.wait();
                p.apply(0, &format!("w{i}"), pick("b")).is_ok()
            })
        })
        .collect();
    let mut wins = 0;
    for h in hs {
        wins += h.join().unwrap() as usize;
    }
    assert_eq!(wins, 1);
    let t = p.snapshot().unwrap();
    assert_eq!((t.revision, t.shots["s"].pick.as_str()), (1, "b"));
}

#[test]
fn retry_replays_after_newer_revision_and_changed_payload_fails() {
    let (_dir, p) = init();
    assert_eq!(p.apply(0, "b", pick("b")).unwrap().revision, 1);
    assert_eq!(p.apply(1, "a", pick("a")).unwrap().revision, 2);
    assert_eq!(p.apply(0, "b", pick("b")).unwrap().revision, 1);
    let t = p.snapshot().unwrap();
    assert_eq!((t.revision, t.shots["s"].pick.as_str()), (2, "a"));
    let err = p.apply(0, "b", pick("a")).unwrap_err();
    assert!(err.to_string().contains("different request"));
    assert!(p.apply(0, "", pick("b")).is_err());
}

#[test]
fn invalid_batch_leaves_document_and_ordered_delta_log_untouched() {
    let (d, p) = init();
    let (before, log) = (doc(&d), d.path().join("history/revisions"));
    let count = fs::read_dir(&log).unwrap().count();
    let mut ops = pick("b");
    ops.push(op(json!({"op":"take.pick","shot":"s","take":"missing"})));
    let err = p.apply(0, "bad", ops).unwrap_err();
    assert!(err.to_string().contains("unknown take"));
    assert_eq!(doc(&d), before);
    assert_eq!(fs::read_dir(&log).unwrap().count(), count);
    assert_eq!(p.snapshot().unwrap().revision, 0);
    assert!(p.deltas(0, 8).unwrap().is_empty());
}

#[test]
fn recovery_finishes_installed_commit_without_operation_record() {
    let (d, p) = init();
    p.apply(0, "b", pick("b")).unwrap();
    p.apply(1, "a", pick("a")).unwrap();
    let s = d.path().join("history");
    fs::rename(s.join("revisions/2.json"), s.join("prepared.json")).unwrap();
    let replay = s
        .join("operations")
        .join(blake3::hash(b"a").to_hex().as_str());
    fs::remove_file(&replay).unwrap();
    let p = Project::open(d.path()).unwrap();
    let t = p.snapshot().unwrap();
    assert_eq!((t.revision, t.shots["s"].pick.as_str()), (2, "a"));
    assert!(!s.join("prepared.json").exists() && replay.exists());
    assert_eq!(p.deltas(0, 8).unwrap().len(), 2);
    assert_eq!(p.apply(1, "a", pick("a")).unwrap().revision, 2);
}

#[test]
fn notes_survive_a_pick_immutably() {
    let (_dir, p) = init();
    let n = op(json!({"op":"note.add","id":"n1","record_frame":10,"text":"keep"}));
    p.apply(0, "note", vec![n]).unwrap();
    let before = p.snapshot().unwrap().notes[0].clone();
    assert_eq!((before.rev, before.source_frame), (0, 10));
    p.apply(1, "b", pick("b")).unwrap();
    let t = p.snapshot().unwrap();
    assert_eq!(t.shots["s"].pick, "b");
    let note = serde_json::to_value(&t.notes[0]).unwrap();
    assert_eq!(serde_json::to_value(&before).unwrap(), note);
    let changes = serde_json::from_value(json!([
        {"op":"timeline.add","id":"branch","copy_from":"main"},
        {"op":"timeline.select","id":"branch"},
        {"op":"note.add","id":"n2","record_frame":3,"text":"branch"},
        {"op":"take.pick","shot":"s","take":"a"}
    ]))
    .unwrap();
    p.apply(2, "branch-note", changes).unwrap();
    let branch = p.snapshot().unwrap();
    assert_eq!(branch.notes[1].rev, 3);
    assert_eq!(
        branch.notes[1].take_hash,
        branch.selected("s").unwrap().digest().unwrap()
    );
    assert_eq!(p.timeline("main").unwrap().notes.len(), 1);
}

#[test]
fn edit_get_pages_by_range_and_rejects_a_stale_cursor() {
    let (_dir, p) = init();
    let first = p.edit_get(None, None, 1).unwrap();
    assert!(matches!(first.items[..], [Item::Clip { .. }]));
    let cursor = first.next.clone().unwrap();
    p.apply(0, "b", pick("b")).unwrap();
    let err = p.edit_get(None, Some(&cursor), 1).unwrap_err();
    assert!(err.to_string().contains("stale viewport cursor"));
    let page = p.edit_get(Some([24, 48]), None, 8).unwrap();
    assert!(matches!(&page.items[..], [Item::Clip { clip, .. }] if clip.id == "c2"));
    assert!(p.edit_get(Some([48, 24]), None, 8).is_err());
}

#[test]
fn manual_edits_and_the_contract_conflict() {
    let (d, p) = init();
    let mut t: ba_edit::Summary = serde_json::from_slice(&doc(&d)).unwrap();
    t.catalog.active = "manual change".into();
    let bytes = serde_json::to_vec_pretty(&t).unwrap();
    fs::write(d.path().join("project.json"), bytes).unwrap();
    let err = p.snapshot().unwrap_err();
    assert!(err.to_string().contains("outside revision"));
    assert!(p.apply(0, "b", pick("b")).is_err());
    let (_dir, p) = open();
    let mut t = timeline();
    let take = t.shots.get_mut("s").unwrap().takes.get_mut("a").unwrap();
    take.available = [0, 24];
    t.clips.truncate(1);
    t.clips[0].at = [0, 30];
    let err = p.init(t).unwrap_err();
    assert!(err.to_string().contains("insufficient handles"));
    p.init(timeline()).unwrap();
    assert!(p.apply(0, "bad", chapter(20)).is_err());
    assert_eq!(p.snapshot().unwrap().revision, 0);
    assert_eq!(p.apply(0, "ok", chapter(24)).unwrap().revision, 1);
}

#[test]
fn mapped_scene_take_round_trips_through_tagged_history() -> anyhow::Result<()> {
    use ba_edit::{Source, Take};
    let (d, p) = init();
    let mut frozen = ba_data_abi::frames::Frozen::new([1920, 1080], &"scene", &"test")?;
    for f in [-1, 1] {
        frozen.mapped.insert(f, ba_data_abi::frames::sha256(&f.to_le_bytes()));
    }
    let media = Take {
        available: [-1, 48],
        source: Source::Scene { frozen },
        scene: None,
        scene_hash: None,
        events: vec![],
    };
    let check = media.digest()?;
    p.apply(
        0,
        "mapped",
        vec![Op::Add {
            shot: "s".into(),
            take: "mapped".into(),
            media: media.clone(),
        }],
    )?;
    let p = Project::open(d.path())?;
    assert_eq!(p.summary()?.revision, 1);
    assert_eq!(p.snapshot()?.shots["s"].takes["mapped"].digest()?, check);
    assert_eq!(p.deltas(0, 1)?.len(), 1);
    p.undo(1, "remove-mapped")?;
    assert!(!p.snapshot()?.shots["s"].takes.contains_key("mapped"));
    p.redo(2, "return-mapped")?;
    assert_eq!(p.snapshot()?.shots["s"].takes["mapped"].digest()?, check);
    let (other, p) = open();
    let mut t = timeline();
    t.shots
        .get_mut("s")
        .unwrap()
        .takes
        .insert("mapped".into(), media);
    p.init(t)?;
    let p = Project::open(other.path())?;
    p.apply(0, "select", pick("mapped"))?;
    assert_eq!(p.snapshot()?.selected("s")?.digest()?, check);
    Ok(())
}

#[test]
fn source_events_preserve_old_take_hashes_and_resolve_every_placement() -> anyhow::Result<()> {
    let legacy = r#"{"available":[1,301],"source":{"kind":"solid","rgb":[0,0,0]}}"#;
    let mut take: ba_edit::Take = serde_json::from_str(legacy)?;
    let original = take.digest()?;
    assert_eq!(serde_json::to_string(&take)?, legacy);
    assert_eq!(
        original,
        blake3::hash(format!(r#"["take:v1",{legacy}]"#).as_bytes())
            .to_hex()
            .as_str()
    );

    // Blood Motion picture 270 is Blender frame 271, including the head handle.
    take.events = serde_json::from_value(json!([{
        "id":"cup_impact_01", "kind":"contact", "source_frame":271,
        "sub_frame_ppm":250000, "sample_offset":500, "tags":["rigidbody","wood"],
        "world_pos_mm":[120,-40,0], "uv_ppm":[520000,610000], "intensity_ppm":850000
    }]))?;
    let pinned = take.digest()?;
    assert_ne!(original, pinned);
    let (dir, p) = init();
    let ops = serde_json::from_value(json!([
        {"op":"take.add","shot":"s","take":"impact","media":take},
        {"op":"take.pick","shot":"s","take":"impact"},
        {"op":"clip.set","clip":{"id":"c1","shot":"s","at":[0,4],"source_in":270}},
        {"op":"clip.set","clip":{"id":"c2","shot":"s","at":[4,7],"source_in":271,
            "ramp":[[0,271],[3,271]]}}
    ]))?;
    p.apply(0, "impact", ops)?;
    let p = Project::open(dir.path().join("project.json"))?;
    let t = p.snapshot()?;
    let sealed = t.selected("s")?;
    assert_eq!(sealed.events, take.events);
    assert_eq!(sealed.digest()?, pinned);
    assert_eq!(sealed.events[0].source_frame - sealed.available[0], 270);
    let all = t.resolve_events(None)?;
    assert_eq!(
        all.iter()
            .map(|e| (e.record_frame, e.sample))
            .collect::<Vec<_>>(),
        [(1, 2500), (4, 8500), (5, 10500), (6, 12500)]
    );
    assert_eq!(t.resolve_events(Some("c2"))?, all[1..]);
    assert_eq!(t.clips[1].record_frames_for(271)?, [4, 5, 6]);
    assert!(t.resolve_events(Some("missing")).is_err());
    p.apply(
        1,
        "slip",
        vec![Op::Slip {
            clip: "c1".into(),
            delta: 1,
        }],
    )?;
    assert_eq!(p.snapshot()?.resolve_events(None)?[0].sample, 500);
    p.undo(2, "undo-slip")?;
    assert_eq!(p.snapshot()?.resolve_events(None)?, all);
    Ok(())
}

#[test]
fn invalid_event_time_identity_or_order_cannot_enter_the_catalog() {
    use ba_edit::SourceEvent;
    let event = |id: &str, f, phase| SourceEvent {
        id: id.into(),
        kind: "contact".into(),
        source_frame: f,
        sub_frame_ppm: phase,
        ..Default::default()
    };
    let (dir, p) = init();
    let before = doc(&dir);
    for events in [
        vec![event("bad", -3, 0)],
        vec![event("bad", 60, 0)],
        vec![event("bad", 0, 1_000_000)],
        vec![event("x", 0, 0), event("x", 1, 1)],
        vec![event("a", 1, 0), event("b", 0, 0)],
        vec![event("a", 0, 2), event("b", 0, 1)],
        vec![event("b", 0, 0), event("a", 0, 0)],
    ] {
        let mut media = timeline().selected("s").unwrap().clone();
        media.events = events;
        // Also validate unpicked takes.
        assert!(
            p.apply(
                0,
                "bad",
                vec![Op::Add {
                    shot: "s".into(),
                    take: "unpicked".into(),
                    media
                }]
            )
            .is_err()
        );
        assert_eq!(doc(&dir), before);
    }
}

#[test]
fn restored_old_head_cannot_erase_a_committed_revision() -> anyhow::Result<()> {
    let (d, p) = init();
    let original = doc(&d);
    let first = p.apply(0, "A", pick("b"))?;
    let journal = d.path().join("history/revisions/1.json");
    let committed = fs::read(&journal)?;
    fs::write(d.path().join("project.json"), original)?;
    let p = Project::open(d.path())?;
    // Retry cannot silently report success with a rolled-back head, and a
    // different writer at the old revision cannot reuse A's slot.
    let replay = p.apply(0, "A", pick("b"));
    let competing = p.apply(0, "B", pick("a"));
    assert!(competing.is_err(), "overwrote revision 1: {competing:?}");
    assert_eq!(fs::read(&journal)?, committed);
    assert_eq!(replay?, first);
    assert_eq!(p.summary()?.revision, 1);
    assert_eq!(p.snapshot()?.shots["s"].pick, "b");
    p.undo(1, "branch")?;
    assert_eq!(p.apply(2, "B", pick("a"))?.revision, 3);
    assert_eq!(p.deltas(0, 10)?[0].committed, first);
    assert_eq!(p.apply(0, "A", pick("b"))?, first);
    Ok(())
}

#[test]
fn recovery_after_revision_install_only_accepts_the_same_prepare() -> anyhow::Result<()> {
    let (d, p) = init();
    let first = p.apply(0, "A", pick("b"))?;
    let history = d.path().join("history");
    let slot = history.join("revisions/1.json");
    let prepared = history.join("prepared.json");
    let replay = history
        .join("operations")
        .join(blake3::hash(b"A").to_hex().as_str());
    let original = fs::read(&slot)?;
    let mut foreign: Value = serde_json::from_slice(&original)?;
    foreign["request"] = json!("different");
    fs::write(&prepared, serde_json::to_vec_pretty(&foreign)?)?;
    assert!(p.summary().is_err());
    assert_eq!(fs::read(&slot)?, original);

    // Crash between installing the revision and writing the operation index.
    fs::remove_file(&prepared)?;
    fs::hard_link(&slot, &prepared)?;
    fs::remove_file(&replay)?;
    assert_eq!(Project::open(d.path())?.apply(0, "A", pick("b"))?, first);
    assert!(!prepared.exists() && replay.exists());
    assert_eq!(fs::read(&slot)?, original);
    Ok(())
}

#[cfg(unix)]
#[test]
fn nested_journal_links_cannot_redirect_project_commits() -> anyhow::Result<()> {
    use std::os::unix::fs::symlink;
    for child in ["revisions", "operations", "timelines", "shots"] {
        let outside = tempfile::tempdir()?;
        let (d, already_open) = open();
        let history = d.path().join("history");
        fs::create_dir(&history)?;
        symlink(outside.path(), history.join(child))?;
        let fresh = Project::open(d.path()).and_then(|p| p.init(timeline()));
        assert!(fresh.is_err(), "accepted linked history/{child}");
        assert!(
            already_open.init(timeline()).is_err(),
            "stale handle followed {child}"
        );
        assert!(!d.path().join("project.json").exists());
        assert_eq!(fs::read_dir(outside.path())?.count(), 0);
    }
    let (d, p) = init();
    let hash = p.catalog()?.timelines["main"].clone();
    let page = d.path().join("history/timelines").join(hash);
    let external = tempfile::tempdir()?;
    fs::rename(&page, external.path().join("copy"))?;
    symlink(external.path().join("copy"), page)?;
    assert!(p.snapshot().is_err(), "followed a nested page directory");
    Ok(())
}

fn wave(dir: &TempDir, name: &str, amp: f32) -> anyhow::Result<()> {
    let mut out = hound::WavWriter::create(
        dir.path().join(name),
        hound::WavSpec {
            channels: 1,
            sample_rate: 48_000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        },
    )?;
    for _ in 0..2048 {
        out.write_sample(amp)?;
    }
    out.finalize()?;
    Ok(())
}

#[test]
fn replacing_a_stem_in_a_fork_preserves_the_other_cuts_waveform() -> anyhow::Result<()> {
    let (d, p) = init();
    wave(&d, "one.wav", 0.05)?;
    wave(&d, "two.wav", 0.40)?;
    let stem = |file| op(json!({"op":"stem.set","stem":{"id":"vox","source":file}}));
    p.apply(0, "main-vox", vec![stem("one.wav")])?;
    p.apply(
        1,
        "fork",
        vec![
            op(json!({"op":"timeline.add","id":"alt","copy_from":"main"})),
            Op::Select { id: "alt".into() },
            stem("two.wav"),
            Op::Select { id: "main".into() },
        ],
    )?;
    let p = Project::open(d.path())?;
    for (name, level) in [("main", 0.05), ("alt", 0.40)] {
        let t = p.timeline(name)?;
        let win = t.window(Some([0, 1]), None, None, 8)?;
        let media = win
            .items
            .iter()
            .find_map(|item| match item {
                Item::Stem { media, .. } => media.as_deref(),
                _ => None,
            })
            .unwrap();
        let asset = p.asset(media)?;
        let idx = p.asset_index(media)?;
        assert_eq!(
            idx.peak_levels[0].channels[0][0][1], level,
            "wrong binding on {name}"
        );
        assert_eq!(t.stems[0].sha256, asset.blob.sha256);
        assert_eq!(asset.blob.blake3, idx.hash);
    }
    Ok(())
}

#[test]
fn equal_size_assets_cannot_swap_cached_peak_evidence() -> anyhow::Result<()> {
    let (d, p) = init();
    for (name, amp) in [("quiet", 0.05), ("loud", 0.4)] {
        wave(&d, name, amp)?;
    }
    let register = |name| op(json!({"op":"media.set","kind":"dialogue","id":name,"path":name}));
    p.apply(0, "waves", vec![register("quiet"), register("loud")])?;
    let quiet = p.asset_index("quiet")?;
    let loud = p.asset_index("loud")?;
    assert_eq!(quiet.bytes, loud.bytes);
    assert_ne!(quiet.hash, loud.hash);
    fs::copy(
        d.path().join(&loud.directory).join("index.json"),
        d.path().join(&quiet.directory).join("index.json"),
    )?;
    let again = p.asset_index("quiet")?;
    assert_eq!(again.hash, quiet.hash);
    assert_eq!(again.peak_levels[0].channels[0][0][1], 0.05);
    assert_eq!(again.peak_levels, quiet.peak_levels);
    Ok(())
}

#[test]
fn viewport_includes_both_sides_of_a_dissolve_across_pages() -> anyhow::Result<()> {
    let (_dir, p) = open();
    let mut cut = timeline();
    cut.shots.insert("white".into(), cut.shots["s"].clone());
    cut.shots.get_mut("white").unwrap().pick = "b".into();
    cut.clips[0].at = [0, 10];
    cut.clips[1].at = [10, 20];
    cut.clips[1].shot = "white".into();
    cut.clips[1].transition = Some(ba_edit::Transition {
        kind: ba_edit::Effect::Dissolve,
        left: 2,
        right: 2,
    });
    p.init(cut)?;
    for range in [[9, 10], [10, 11]] {
        let first = p.edit_get(Some(range), None, 1)?;
        assert!(matches!(&first.items[..],[Item::Clip{clip,..}] if clip.id=="c1"));
        let cursor = first.next.expect("a visible contributor was hidden");
        let second = p.edit_get(Some(range), Some(&cursor), 1)?;
        assert!(
            matches!(&second.items[..],[Item::Clip{clip,..}] if clip.id=="c2" && clip.transition.is_some())
        );
        assert!(second.next.is_none());
    }
    for range in [[7, 8], [12, 13]] {
        assert_eq!(p.edit_get(Some(range), None, 8)?.items.len(), 1);
    }
    Ok(())
}
