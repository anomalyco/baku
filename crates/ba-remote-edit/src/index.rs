//! Source-time lookups. Only relative hints survive indexing; the frame
//! reader must scope them again when it opens the actual pictures.
use anyhow::{Result, ensure};
use ba_edit::{Blob, PinnedFrame, Project, Source, Timeline};
use ba_ui_rpc::binary::{EditRange, EditShot, EditTake};
use serde::Deserialize;
use serde_json::Value;
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs,
    path::PathBuf,
    time::SystemTime,
};

const FRAME_LIMIT: u64 = 64 << 20;

pub struct Index {
    pub shots: Vec<EditShot>,
    pub files: HashMap<(String, String, i32), String>,
    pub discovery: Discovery,
}

type Signature = (SystemTime, u64);

// Directory mtimes alone miss same-tick creates and producers that open an
// empty placeholder, then fill it in place. Fingerprint the actual usable
// names. Use exactly the listing fed to the index; never rescan between them.
#[derive(Default, PartialEq)]
pub struct Discovery {
    blobs: Option<Signature>,
    lists: HashMap<String, (bool, blake3::Hash)>,
}
const MAX_ENTRIES: usize = 1_000_000;
fn listing(
    project: &Project,
    hint: &str,
    dirs: bool,
    left: &mut usize,
) -> Result<(Vec<String>, blake3::Hash)> {
    let mut names = Vec::new();
    let mut bytes = 8 << 20;
    if let Some((path, _)) = directory(project, hint) {
        for entry in fs::read_dir(path)? {
            debit(left, 1)?;
            let entry = entry?;
            let Ok(name) = entry.file_name().into_string() else {
                continue;
            };
            if dirs {
                if !component(&name) || name.starts_with('.') || !entry.file_type()?.is_dir() {
                    continue;
                }
            } else if !name.starts_with("frame_")
                || !entry
                    .metadata()
                    .is_ok_and(|m| m.is_file() && (1..=FRAME_LIMIT).contains(&m.len()))
            {
                continue;
            }
            debit(&mut bytes, name.len() + size_of::<String>())?;
            names.push(name);
        }
    }
    names.sort_unstable();
    let mut hash = blake3::Hasher::new();
    for n in &names {
        hash.update(n.as_bytes()).update(&[0]);
    }
    Ok((names, hash.finalize()))
}
impl Discovery {
    pub fn changed(&self, project: &Project) -> bool {
        if directory(project, "media/blobs").map(|(_, stamp)| stamp) != self.blobs {
            return true;
        }
        let mut left = MAX_ENTRIES;
        self.lists.iter().any(|(hint, (dirs, old))| {
            !matches!(listing(project, hint, *dirs, &mut left), Ok((_, hash)) if &hash == old)
        })
    }
}

// The page digest also covers the frozen proof. Only deserialize the
// receipts and locators, once per take rather than once per frame window.
#[derive(Deserialize)]
struct Reel {
    frames: BTreeMap<i32, PinnedFrame>,
}

struct Scan<'a> {
    project: &'a Project,
    blobs: Option<PathBuf>,
    index: Index,
    entries: usize,
    pages: usize,
    strings: usize,
    metadata: usize,
}

fn name(s: &str) -> bool {
    !s.is_empty() && s.len() <= 256 && !s.chars().any(char::is_control)
}

fn component(s: &str) -> bool {
    name(s) && !s.contains(['/', '\\', ':']) && !s.ends_with(['.', ' '])
}

// Only list/stat here. Reject aliases at each level and check that the
// resolved directory is still under the canonical project directory.
fn directory(project: &Project, hint: &str) -> Option<(PathBuf, Signature)> {
    if hint.len() > 1024 {
        return None;
    }
    let mut path = project.directory().to_owned();
    for part in hint.split('/') {
        if !component(part) {
            return None;
        }
        path.push(part);
        let meta = fs::symlink_metadata(&path).ok()?;
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            if meta.file_attributes() & 0x400 != 0 {
                return None; // Directory junction or other reparse point.
            }
        }
        if !meta.is_dir() {
            return None;
        }
    }
    let path = path.canonicalize().ok()?;
    if !path.starts_with(project.directory()) {
        return None;
    }
    let meta = fs::symlink_metadata(&path).ok()?;
    Some((path, (meta.modified().ok()?, meta.len())))
}

fn digest(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit())
}

fn debit(left: &mut usize, n: usize) -> Result<()> {
    ensure!(*left >= n, "edit index limit exceeded");
    *left -= n;
    Ok(())
}

impl Scan<'_> {
    fn watch(&mut self, hint: &str, dirs: bool) -> Result<Vec<String>> {
        if hint.len() > 1024 {
            return Ok(vec![]);
        }
        debit(&mut self.strings, hint.len() + 64)?;
        let (names, hash) = listing(self.project, hint, dirs, &mut self.entries)?;
        self.index.discovery.lists.insert(hint.into(), (dirs, hash));
        Ok(names)
    }

    fn page<T: serde::de::DeserializeOwned>(
        &mut self,
        path: &str,
        pin: Option<&str>,
        limit: usize,
    ) -> Result<Option<T>> {
        if pin.is_some_and(|s| !digest(s)) {
            return Ok(None);
        }
        let Ok(bytes) = self.project.read_scoped(path, limit) else {
            return Ok(None);
        };
        debit(&mut self.pages, bytes.len())?;
        if pin.is_some_and(|s| blake3::hash(&bytes).to_hex().as_str() != s) {
            return Ok(None);
        }
        Ok(serde_json::from_slice(&bytes).ok())
    }

    fn blob_present(&self, blob: &Blob) -> bool {
        digest(&blob.blake3)
            && blob.path.strip_prefix("media/blobs/") == Some(blob.blake3.as_str())
            && (1..=FRAME_LIMIT).contains(&blob.bytes)
            && self.blobs.as_ref().is_some_and(|dir| {
                fs::symlink_metadata(dir.join(&blob.blake3))
                    .is_ok_and(|m| m.is_file() && m.len() == blob.bytes)
            })
    }

    // Called in ascending source order. A gap, even a single missing
    // blob in the middle of a sealed reel, starts another range.
    fn frame(&mut self, shot: &str, take: &mut EditTake, n: i32, hint: String) -> Result<()> {
        debit(&mut self.strings, shot.len() + take.id.len() + hint.len())?;
        ensure!(self.index.files.len() < 1_000_000, "too many edit frames");
        self.index
            .files
            .insert((shot.to_owned(), take.id.clone(), n), hint);
        if let Some(last) = take.ranges.last_mut().filter(|r| r.end == n) {
            last.end += 1;
        } else {
            ensure!(take.ranges.len() < 65536, "too many edit ranges");
            debit(&mut self.metadata, 16)?;
            take.ranges.push(EditRange {
                start: n,
                end: n + 1,
            });
        }
        Ok(())
    }

    fn reel(&mut self, shot: &str, take: &mut EditTake, hash: &str) -> Result<()> {
        let path = format!("history/reels/{hash}.json");
        let Some(reel) = self.page::<Reel>(&path, Some(hash), 32 << 20)? else {
            return Ok(());
        };
        for (n, frame) in reel.frames {
            if (take.start..take.end).contains(&n)
                && frame.receipt.frame == n
                && frame.receipt.blob == frame.blob.sha256
                && frame.receipt.bytes == frame.blob.bytes
                && self.blob_present(&frame.blob)
            {
                self.frame(shot, take, n, frame.blob.path)?;
            }
        }
        Ok(())
    }

    fn still(&mut self, shot: &str, take: &mut EditTake, hash: &str) -> Result<()> {
        // Charge the maximum asset page size before resolving this pin.
        debit(&mut self.pages, 1 << 20)?;
        if digest(hash)
            && let Ok(blob) = self.project.asset_blob(hash)
            && self.blob_present(&blob)
        {
            for n in take.start..take.end {
                self.frame(shot, take, n, blob.path.clone())?;
            }
        }
        Ok(())
    }

    fn loose(&mut self, shot: &str, take: &mut EditTake, hint: &str) -> Result<()> {
        let mut frames = BTreeMap::new();
        for file in self.watch(hint, false)? {
            let Some((code, ext)) = file.strip_prefix("frame_").and_then(|s| s.rsplit_once('.'))
            else {
                continue;
            };
            let Ok(n) = code.parse::<i32>() else { continue };
            if !(take.start..take.end).contains(&n)
                || !matches!(ext, "png" | "jpg" | "jpeg" | "exr" | "webp")
                || code != format!("{n:04}")
            {
                continue;
            }
            // Prefer the standard PNG, independent of directory order.
            let rank = (ext != "png", file);
            if frames.get(&n).is_none_or(|old| rank < *old) {
                frames.insert(n, rank);
            }
        }
        for (n, (_, file)) in frames {
            self.frame(shot, take, n, format!("{hint}/{file}"))?;
        }
        Ok(())
    }

    fn describe(&mut self, take: &mut EditTake, scene: &Value) -> Result<()> {
        let camera = &scene["camera"];
        take.camera = label(camera).unwrap_or_default().to_owned();
        take.lens = camera["lens_mm"]
            .as_f64()
            .or_else(|| scene["lens_mm"].as_f64())
            .map(|v| v as f32)
            .filter(|v| v.is_finite() && *v > 0.)
            .unwrap_or_default();
        debit(&mut self.metadata, 32 + take.id.len() + take.camera.len())?;
        if let Some(objects) = scene["objects"].as_array() {
            for object in objects.iter().take(256).filter_map(label) {
                debit(&mut self.metadata, 16 + object.len())?;
                take.objects.push(object.to_owned());
            }
        }
        Ok(())
    }

    fn alternates(
        &mut self,
        shot: &str,
        registered: &ba_edit::Shot,
        scene: &Value,
        takes: &mut Vec<EditTake>,
    ) -> Result<()> {
        let root = format!("shots/{shot}/frames");
        let first = takes.len();
        for id in self.watch(&root, true)? {
            if registered.takes.contains_key(&id) {
                continue;
            }
            let hint = format!("{root}/{id}");
            let mut take = empty(id, [i32::MIN, i32::MAX], false);
            self.loose(shot, &mut take, &hint)?;
            if let (Some(a), Some(b)) = (take.ranges.first(), take.ranges.last()) {
                take.start = a.start;
                take.end = b.end;
                self.describe(&mut take, scene)?;
                takes.push(take);
            }
        }
        takes[first..].sort_unstable_by(|a, b| a.id.cmp(&b.id));
        Ok(())
    }
}

fn label(v: &Value) -> Option<&str> {
    v.as_str()
        .or_else(|| v["name"].as_str())
        .filter(|s| name(s))
}

fn empty(id: String, [start, end]: [i32; 2], registered: bool) -> EditTake {
    EditTake {
        id,
        start,
        end,
        registered,
        camera: String::new(),
        lens: 0.,
        objects: Vec::new(),
        ranges: Vec::new(),
    }
}

pub fn index(project: &Project, t: &Timeline) -> Result<Index> {
    ensure!(t.shots.len() <= 65536, "too many edit shots");
    let mut scan = Scan {
        project,
        blobs: None,
        index: Index {
            shots: Vec::new(),
            files: HashMap::new(),
            discovery: Discovery::default(),
        },
        entries: MAX_ENTRIES,
        pages: 512 << 20,
        strings: 128 << 20,
        // Leave space for the rest of the snapshot. Charging at least
        // 16 bytes per item also bounds the BKU1 aggregate item count.
        metadata: 3 << 20,
    };
    if let Some((path, stamp)) = directory(project, "media/blobs") {
        scan.blobs = Some(path);
        scan.index.discovery.blobs = Some(stamp);
    }
    ensure!(t.notes.len() <= 65536, "too many edit notes");
    let retakes: HashSet<_> = t
        .notes
        .iter()
        .filter_map(|n| n.id.strip_prefix("retake:"))
        .collect();
    for (shot, record) in &t.shots {
        ensure!(name(shot) && name(&record.pick), "invalid edit shot");
        debit(&mut scan.metadata, 16 + shot.len() + record.pick.len())?;
        let local: Value = if component(shot) {
            scan.page(&format!("shots/{shot}/scene.json"), None, 1 << 20)?
                .unwrap_or_default()
        } else {
            Value::Null
        };
        let mut takes = Vec::new();
        for (id, source) in &record.takes {
            ensure!(name(id), "invalid edit take");
            let mut take = empty(id.clone(), source.available, true);
            if let Some(pin) = &source.scene_hash {
                let scene = scan.page(&format!("history/scenes/{pin}.json"), Some(pin), 1 << 20)?;
                scan.describe(&mut take, scene.as_ref().unwrap_or(&Value::Null))?;
            } else {
                scan.describe(&mut take, &local)?;
            }
            match &source.source {
                Source::Reel { index } => scan.reel(shot, &mut take, index)?,
                Source::Raster { index, path, .. } => {
                    let page = format!("history/rasters/{index}.json");
                    let sequence = path.contains('#');
                    let count = if sequence {
                        take.end.abs_diff(take.start) as usize
                    } else {
                        1
                    };
                    if let Some(blobs) = scan.page::<Vec<Blob>>(&page, Some(index), 32 << 20)?
                        && blobs.len() == count
                    {
                        for (i, n) in (take.start..take.end).enumerate() {
                            let blob = &blobs[if sequence { i } else { 0 }];
                            if scan.blob_present(blob) {
                                scan.frame(shot, &mut take, n, blob.path.clone())?;
                            }
                        }
                    }
                }
                Source::Image { asset_hash, .. } => scan.still(shot, &mut take, asset_hash)?,
                Source::Frames { directory, .. } | Source::Sequence { directory, .. } => {
                    scan.loose(shot, &mut take, directory)?;
                }
                _ if component(shot) && component(id) => {
                    scan.loose(shot, &mut take, &format!("shots/{shot}/frames/{id}"))?;
                }
                _ => {}
            }
            takes.push(take);
        }
        if component(shot) {
            scan.alternates(shot, record, &local, &mut takes)?;
        }
        ensure!(takes.len() <= 65536, "too many edit takes");
        scan.index.shots.push(EditShot {
            id: shot.clone(),
            pick: record.pick.clone(),
            retake: retakes.contains(shot.as_str()),
            takes,
        });
    }
    Ok(scan.index)
}

#[cfg(test)]
fn test_project(root: &std::path::Path) -> Result<Project> {
    let p = Project::open(root)?;
    p.init(serde_json::from_value(serde_json::json!({
        "schema":"baku.edit/1", "rate":[24,1], "canvas":[32,16],
        "shots":{"opening":{"pick":"base","takes":{"base":{
            "available":[1,2],"source":{"kind":"solid","rgb":[0,0,0]}
        }}}},
        "clips":[{"id":"clip","shot":"opening","at":[0,1],"source_in":1}]
    }))?)?;
    Ok(p)
}

#[cfg(test)]
fn test_frame(id: &str, take: &str, generation: u64) -> ba_ui_rpc::binary::Call {
    ba_ui_rpc::binary::Call::EditFrame {
        project_id: id.into(),
        shot: "opening".into(),
        take: take.into(),
        source_frame: 1,
        max_width: 0,
        max_height: 0,
        format: 0,
        slot: 0,
        generation,
        prefetch: false,
        client_id: 1,
    }
}

#[test]
fn raster_holds_are_served_from_pinned_originals() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let project = test_project(dir.path())?;
    let card = dir.path().join("card.webp");
    image::RgbaImage::from_pixel(32, 16, image::Rgba([255, 64, 0, 128])).save(&card)?;
    let op = serde_json::from_value(
        serde_json::json!({"op":"take.add","shot":"opening","take":"card","media":{
            "available":[-1,3],"source":{"kind":"raster","path":"card.webp"}
        }}),
    )?;
    project.apply(0, "pin", vec![op])?;
    fs::remove_file(card)?;
    let files = index(&project, &project.inspect()?)?.files;
    for f in -1..3 {
        let blob = &files[&("opening".into(), "card".into(), f)];
        let bytes = project.read_scoped(blob, 64 << 20)?;
        crate::media::transcode(&bytes, 32, 16, 2)?;
    }
    Ok(())
}

#[tokio::test]
async fn discover_new_takes_and_frames_without_a_revision_change() -> Result<()> {
    use crate::Registry;
    use ba_ui_rpc::binary::{Call, Response};
    use std::sync::Arc;

    let dir = tempfile::tempdir()?;
    let frames = dir.path().join("shots/opening/frames");
    fs::create_dir_all(&frames)?;
    test_project(dir.path())?;
    #[cfg(unix)]
    fs::File::open(&frames)?.set_modified(SystemTime::UNIX_EPOCH)?;
    let registry = Registry::open(&[dir.path().to_owned()], false, "desk".into())?;
    let (id, slots) = registry.session().pop_first().unwrap();
    let rpc = |call| registry.handle(call, slots.clone(), true, Arc::new(|| true));
    let snapshot = |since_rev| Call::EditSnapshot {
        project_id: id.clone(),
        since_rev,
    };
    let poll = || snapshot(Some(0));
    assert!(matches!(
        rpc(snapshot(None)).await.0,
        Response::EditSnapshot { snapshot: Some(v) } if v.shots[0].takes.len() == 1
    ));
    assert_eq!(
        rpc(poll()).await.0,
        Response::EditSnapshot { snapshot: None }
    );

    let take = frames.join("review");
    fs::create_dir(&take)?;
    let write = |n: i32, value: u8| {
        image::RgbImage::from_pixel(32, 16, image::Rgb([value; 3]))
            .save(take.join(format!("frame_{n:04}.png")))
    };
    write(1, 42)?;
    #[cfg(unix)]
    fs::File::open(&take)?.set_modified(SystemTime::UNIX_EPOCH)?;
    for _ in 0..2 {
        assert!(matches!(
            rpc(poll()).await.0,
            Response::EditSnapshot { snapshot: Some(v) }
                if v.revision == 0 && v.shots[0].takes[1].id == "review"
        ));
    }
    let frame = |generation| test_frame(&id, "review", generation);
    assert_eq!(rpc(frame(1)).await.1.as_ref(), &[42; 32 * 16 * 3]);
    // Overwrite just the existing file, with no sibling or parent change.
    let plate = take.join("frame_0001.png");
    let stamp = fs::metadata(&plate)?.modified()?;
    write(1, 81)?;
    fs::OpenOptions::new()
        .write(true)
        .open(&plate)?
        .set_modified(stamp)?;
    assert_eq!(rpc(frame(2)).await.1.as_ref(), &[81; 32 * 16 * 3]);
    fs::write(take.join("frame_0002.png"), [])?;
    assert!(
        matches!(rpc(poll()).await.0,Response::EditSnapshot{snapshot:Some(v)} if v.shots[0].takes[1].end==2)
    );
    write(2, 97)?;
    #[cfg(unix)]
    fs::File::open(&take)?.set_modified(SystemTime::UNIX_EPOCH)?;
    assert!(matches!(
        rpc(poll()).await.0,
        Response::EditSnapshot { snapshot: Some(v) } if v.shots[0].takes[1].end == 3
    ));
    assert_eq!(rpc(frame(3)).await.1.as_ref(), &[81; 32 * 16 * 3]);
    write(3, 111)?;
    #[cfg(unix)]
    fs::File::open(&take)?.set_modified(SystemTime::UNIX_EPOCH)?;
    assert!(
        matches!(rpc(poll()).await.0,Response::EditSnapshot{snapshot:Some(v)} if v.shots[0].takes[1].end==4)
    );
    Ok(())
}

#[tokio::test]
async fn add_and_pick_a_discovered_take() -> Result<()> {
    use crate::Registry;
    use ba_ui_rpc::binary::{Call, EditOp, Response};
    use std::sync::Arc;
    let dir = tempfile::tempdir()?;
    let root = dir.path().join("movie");
    let source = root.join("shots/opening/frames/review");
    fs::create_dir(&root)?;
    let p = test_project(&root)?;
    let head = root.join("project.json");
    let stamp = fs::metadata(&head)?.modified()?;
    let registry = Registry::open(&[root], false, "desk".into())?;
    let (id, slots) = registry.session().pop_first().unwrap();
    let rpc = |call| registry.handle(call, slots.clone(), true, Arc::new(|| true));
    // TakeAdd also discovers an alternate without a preceding snapshot.
    fs::create_dir_all(&source)?;
    image::RgbImage::from_pixel(32, 16, image::Rgb([42, 81, 97]))
        .save(source.join("frame_0001.png"))?;
    let add = Call::EditApply {
        project_id: id.clone(),
        expected_rev: 0,
        client_op_id: "register".into(),
        op: EditOp::TakeAdd {
            shot: "opening".into(),
            take: "review".into(),
            from_take: "review".into(),
        },
    };
    let receipt = rpc(add.clone()).await;
    assert!(matches!(receipt.0, Response::EditApply { new_rev: 1, .. }));
    // The first frame after apply must work even without a metadata poll.
    fs::OpenOptions::new()
        .write(true)
        .open(&head)?
        .set_modified(stamp)?;
    let frame = |generation| test_frame(&id, "review", generation);
    assert_eq!(rpc(frame(1)).await.1.as_ref(), [42, 81, 97].repeat(32 * 16));
    assert_eq!(receipt, rpc(add).await);
    let pick = Call::EditApply {
        project_id: id.clone(),
        expected_rev: 1,
        client_op_id: "pick".into(),
        op: EditOp::TakePick {
            shot: "opening".into(),
            take: "review".into(),
        },
    };
    assert!(matches!(
        rpc(pick).await.0,
        Response::EditApply { new_rev: 2, .. }
    ));
    fs::remove_file(source.join("frame_0001.png"))?;
    assert_eq!(rpc(frame(2)).await.1.as_ref(), [42, 81, 97].repeat(32 * 16));

    // External edits bypass the registry's explicit invalidation.
    let stamp = fs::metadata(&head)?.modified()?;
    p.apply(
        2,
        "external",
        vec![ba_edit::Op::Retake {
            shot: "opening".into(),
            flagged: true,
        }],
    )?;
    fs::OpenOptions::new()
        .write(true)
        .open(&head)?
        .set_modified(stamp)?;
    let snapshot = rpc(Call::EditSnapshot {
        project_id: id,
        since_rev: Some(2),
    })
    .await;
    assert!(matches!(
        snapshot.0,
        Response::EditSnapshot { snapshot: Some(v) } if v.revision == 3 && v.shots[0].retake
    ));
    Ok(())
}
