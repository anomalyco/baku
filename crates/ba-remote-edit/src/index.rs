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
};

const FRAME_LIMIT: u64 = 64 << 20;

pub struct Index {
    pub shots: Vec<EditShot>,
    pub files: HashMap<(String, String, i32), String>,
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
fn directory(project: &Project, hint: &str) -> Option<PathBuf> {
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
    path.starts_with(project.directory()).then_some(path)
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
        let Some(dir) = directory(self.project, hint).and_then(|p| fs::read_dir(p).ok()) else {
            return Ok(());
        };
        let mut frames = BTreeMap::new();
        for entry in dir {
            debit(&mut self.entries, 1)?;
            let Ok(entry) = entry else { continue };
            let Ok(file) = entry.file_name().into_string() else {
                continue;
            };
            let Some((code, ext)) = file.strip_prefix("frame_").and_then(|s| s.rsplit_once('.'))
            else {
                continue;
            };
            let Ok(n) = code.parse::<i32>() else { continue };
            if !(take.start..take.end).contains(&n)
                || !matches!(ext, "png" | "jpg" | "jpeg" | "exr")
                || code != format!("{n:04}")
                || !entry
                    .metadata()
                    .is_ok_and(|m| m.is_file() && (1..=FRAME_LIMIT).contains(&m.len()))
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
        let Some(dir) = directory(self.project, &root).and_then(|p| fs::read_dir(p).ok()) else {
            return Ok(());
        };
        let first = takes.len();
        for entry in dir {
            debit(&mut self.entries, 1)?;
            let Ok(entry) = entry else { continue };
            let Ok(id) = entry.file_name().into_string() else {
                continue;
            };
            if !component(&id)
                || id.starts_with('.')
                || registered.takes.contains_key(&id)
                || !entry.file_type().is_ok_and(|kind| kind.is_dir())
            {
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
        blobs: directory(project, "media/blobs"),
        index: Index {
            shots: Vec::new(),
            files: HashMap::new(),
        },
        entries: 1_000_000,
        pages: 512 << 20,
        strings: 128 << 20,
        // Leave space for the rest of the snapshot. Charging at least
        // 16 bytes per item also bounds the BKU1 aggregate item count.
        metadata: 3 << 20,
    };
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

#[tokio::test]
async fn add_and_pick_a_discovered_take() -> Result<()> {
    use crate::{Registry, Slots};
    use ba_edit::Project;
    use ba_ui_rpc::binary::{Call, EditOp, Response};
    use std::sync::Arc;
    let dir = tempfile::tempdir()?;
    let root = dir.path().join("movie");
    let source = root.join("shots/opening/frames/review");
    std::fs::create_dir_all(&source)?;
    image::RgbImage::from_pixel(32, 16, image::Rgb([42, 81, 97]))
        .save(source.join("frame_0001.png"))?;
    let p = Project::open(&root)?;
    p.init(serde_json::from_value(serde_json::json!({
        "schema":"baku.edit/1", "rate":[24,1], "canvas":[32,16],
        "shots":{"opening":{"pick":"base","takes":{"base":{
            "available":[1,2],"source":{"kind":"solid","rgb":[0,0,0]}
        }}}},
        "clips":[{"id":"clip","shot":"opening","at":[0,1],"source_in":1}]
    }))?)?;
    let registry = Registry::open(&[root], false, "desk".into())?;
    let id = registry.session().into_keys().next().unwrap();
    let slots = Arc::new(Slots::default());
    let rpc = |call| registry.handle(call, slots.clone(), true, Arc::new(|| true));
    let add = Call::EditApply {
        project_id: id.clone(),
        expected_rev: 0,
        client_op_id: "register".into(),
        op: EditOp::TakeAdd {
            shot: "opening".into(),
            take: "chosen".into(),
            from_take: "review".into(),
        },
    };
    let receipt = rpc(add.clone()).await;
    assert!(matches!(receipt.0, Response::EditApply { new_rev: 1, .. }));
    assert_eq!(receipt, rpc(add).await);
    let pick = Call::EditApply {
        project_id: id.clone(),
        expected_rev: 1,
        client_op_id: "pick".into(),
        op: EditOp::TakePick {
            shot: "opening".into(),
            take: "chosen".into(),
        },
    };
    assert!(matches!(
        rpc(pick).await.0,
        Response::EditApply { new_rev: 2, .. }
    ));
    std::fs::remove_file(source.join("frame_0001.png"))?;
    let (_, pixels) = rpc(Call::EditFrame {
        project_id: id,
        shot: "opening".into(),
        take: "chosen".into(),
        source_frame: 1,
        max_width: 0,
        max_height: 0,
        format: 0,
        slot: 0,
        generation: 1,
        prefetch: false,
    })
    .await;
    assert_eq!(pixels.as_ref(), [42, 81, 97].repeat(32 * 16));
    Ok(())
}
