//! Disk observations are hints, never project state. Recheck paths during
//! import and seal the selected bytes into ordinary, immutable edit reels.
use crate::{Project, Shot, Take, Timeline, catalog::valid_id};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Component, Path},
    time::UNIX_EPOCH,
};

mod import;
pub(crate) use import::version;
mod render;
pub use render::{frame_lock, mark_delivery, register_render, render_lock};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op", deny_unknown_fields)]
pub enum PathOp {
    #[serde(rename = "take.add")]
    Add {
        shot: String,
        take: Option<String>,
        path: String,
    },
    #[serde(rename = "take.pick")]
    Pick {
        shot: String,
        take: Option<String>,
        path: String,
    },
    #[serde(rename = "media.set")]
    Set { shot: String, path: String },
}

#[derive(Debug, Serialize)]
pub struct DiskTake {
    pub shot: String,
    pub take: String,
    pub path: String,
    pub available: [i32; 2],
    pub frames: u32,
    pub contiguous: bool,
    pub complete: bool,
    pub registered: bool,
    pub mtime_ms: u128,
    #[serde(skip)]
    files: Vec<String>,
    #[serde(skip)]
    movie: bool,
}

pub(crate) fn component(name: &str) -> bool {
    valid_id(name).is_ok() && !name.contains(['/', '\\', ':']) && !matches!(name, "." | "..")
}

pub(crate) fn relative(path: &Path) -> Result<String> {
    Ok(path
        .to_str()
        .context("non-UTF8 path")?
        .replace(std::path::MAIN_SEPARATOR, "/"))
}

fn extension(name: &str) -> &'static str {
    let ext = name.rsplit_once('.').map_or("", |(_, ext)| ext);
    ["png", "jpg", "jpeg", "webp", "exr", "mp4", "mov"]
        .into_iter()
        .find(|e| ext.eq_ignore_ascii_case(e))
        .unwrap_or("")
}

fn numbered(name: &str) -> Option<(&str, i32)> {
    let (stem, _) = name.rsplit_once('.')?;
    let prefix = stem.trim_end_matches(|c: char| c.is_ascii_digit());
    let prefix = prefix
        .strip_suffix('-')
        .filter(|s| *s == "frame_")
        .unwrap_or(prefix);
    Some((prefix, stem[prefix.len()..].parse().ok()?))
}

// Include all placements, retime extrema and transition handles. A hold
// consumes one source frame even if it lasts the entire cut.
fn required(t: &Timeline, shot: &str) -> Result<Option<[i32; 2]>> {
    let mut result = None;
    for (i, _) in t.clips.iter().enumerate().filter(|(_, c)| c.shot == shot) {
        let [a, b] = t.source_bounds(i)?;
        result = Some(result.map_or([a, b], |[x, y]: [i32; 2]| [x.min(a), y.max(b)]));
    }
    Ok(result)
}

fn alignment([a, b]: [i32; 2], need: Option<[i32; 2]>, old: Option<&Take>) -> Option<i32> {
    let Some([lo, hi]) = need else { return Some(0) };
    if a <= lo && hi <= b {
        return Some(0);
    }
    // Rebase the original source origin, never the first *used* frame.
    // Otherwise an unfinished prefix can silently erase a trim.
    let delta = a.checked_sub(old?.available[0])?;
    (delta != 0 && a <= lo.checked_add(delta)? && hi.checked_add(delta)? <= b).then_some(delta)
}

/// Leave compatible source coordinates alone. When a delivery starts on
/// another frame (e.g. a zero-based board and one-based render), move all
/// placements together, retaining their relative slips, ramps and handles.
pub(crate) fn pick(
    t: &mut Timeline,
    shot: &str,
    take: &str,
    slot: &Shot,
    ops: &mut Vec<crate::Op>,
) -> Result<()> {
    let old = slot.takes.get(t.picks.get(shot).unwrap_or(&slot.pick));
    if let Some(delta) = alignment(slot.takes[take].available, required(t, shot)?, old)
        && delta != 0
    {
        for c in t.clips.iter_mut().filter(|c| c.shot == shot) {
            c.source_in = c
                .source_in
                .checked_add(delta)
                .context("take origin overflow")?;
            for knot in &mut c.ramp {
                knot[1] = knot[1].checked_add(delta).context("take origin overflow")?;
            }
            ops.push(crate::Op::Slip {
                clip: c.id.clone(),
                delta,
            });
        }
    }
    t.picks.insert(shot.into(), take.into());
    Ok(())
}

impl Project {
    pub(crate) fn find_take(&self, shot: &str, take: &str) -> Result<String> {
        ensure!(
            component(shot) && component(take),
            "invalid shot or take path"
        );
        for parent in [format!("shots/{shot}/frames"), format!("shots/{shot}")] {
            let path = format!("{parent}/{take}");
            if self.media(&path).is_ok() {
                return Ok(path);
            }
            if let Ok(dir) = self.media(&parent) {
                for entry in fs::read_dir(dir)? {
                    let entry = entry?;
                    let file = entry.path();
                    if file.file_stem().is_some_and(|s| s == take) && entry.file_type()?.is_file() {
                        return relative(file.strip_prefix(&self.root)?);
                    }
                }
            }
        }
        bail!("no take on disk")
    }
    fn probe(
        &self,
        t: &Timeline,
        shot: &str,
        name: Option<&str>,
        path: &str,
        discovery: bool,
    ) -> Result<DiskTake> {
        valid_id(shot)?;
        let file = self.media(path)?;
        let hint = Path::new(path);
        let meta = file.metadata()?;
        let directory = meta.is_dir();
        let stem = if directory {
            hint.file_name()
        } else {
            hint.file_stem()
        };
        let take = name
            .or_else(|| stem?.to_str())
            .context("missing take name")?;
        valid_id(take)?;
        let registered = t.shots.get(shot).and_then(|s| s.takes.get(take));
        let mut images = Vec::new();
        let mut movies = Vec::new();
        let mut add = |name: String| match extension(&name) {
            "png" | "jpg" | "jpeg" | "webp" | "exr" => images.push(name),
            "mp4" | "mov" => movies.push(name),
            _ => {}
        };
        if directory {
            for entry in fs::read_dir(&file)? {
                let entry = entry?;
                let Ok(name) = entry.file_name().into_string() else {
                    continue;
                };
                if name.starts_with('.') {
                    continue;
                }
                let ty = entry.file_type()?;
                if ty.is_dir() {
                    continue;
                }
                ensure!(
                    ty.is_file() && component(&name),
                    "unexpected file in take: {name}"
                );
                add(name);
            }
        } else {
            ensure!(meta.is_file(), "expected a media file");
            add(hint
                .file_name()
                .and_then(|n| n.to_str())
                .context("missing filename")?
                .into());
        }
        let need = required(t, shot)?;
        let movie = images.is_empty();
        let child = |name: &str| {
            if directory {
                format!("{}/{name}", path.trim_end_matches('/'))
            } else {
                path.to_owned()
            }
        };
        let (files, frames, available, contiguous) = if movie {
            ensure!(movies.len() == 1, "expected one movie or an image sequence");
            let source = child(&movies[0]);
            let source_path = self.media(&source)?;
            let n = if discovery && let Some(take) = registered {
                take.available[0].abs_diff(take.available[1])
            } else {
                crate::codec::probe_movie(&source_path)?
            };
            (vec![source], n, [0, i32::try_from(n)?], true)
        } else if images.len() == 1 && (!directory || numbered(&images[0]).is_none()) {
            (vec![child(&images[0])], 1, need.unwrap_or([0, 1]), true)
        } else {
            let mut rows = Vec::with_capacity(images.len());
            let mut pattern = None;
            for image in &images {
                let (prefix, f) = numbered(image).context("ambiguous unnumbered images")?;
                let key = (prefix, extension(image));
                ensure!(pattern.get_or_insert(key) == &key, "mixed image sequences");
                rows.push((f, image));
            }
            rows.sort_unstable_by_key(|r| r.0);
            let a = rows[0].0;
            let b = rows
                .last()
                .unwrap()
                .0
                .checked_add(1)
                .context("frame overflow")?;
            let contiguous = rows.windows(2).all(|w| w[1].0 == w[0].0 + 1);
            let frames = rows.len().try_into()?;
            (
                rows.into_iter().map(|(_, n)| child(n)).collect(),
                frames,
                [a, b],
                contiguous,
            )
        };
        ensure!(frames > 0 && frames <= 1_000_000, "take frame limit");
        // Replacing a file in place need not update its directory's mtime.
        // The last frame also tracks a completed overwrite without stat'ing
        // every frame of every sequence during a viewport query.
        let mut modified = meta.modified()?;
        if directory && let Some(last) = files.last() {
            let last = fs::symlink_metadata(self.root.join(last))?;
            ensure!(last.is_file(), "expected regular frame");
            modified = modified.max(last.modified()?);
        }
        Ok(DiskTake {
            shot: shot.into(),
            take: take.into(),
            path: path.into(),
            available,
            frames,
            contiguous,
            complete: contiguous && alignment(available, need, t.selected(shot).ok()).is_some(),
            registered: registered.is_some(),
            mtime_ms: modified
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis(),
            files,
            movie,
        })
    }

    fn candidates(&self, t: &Timeline, shot: &str) -> Vec<DiskTake> {
        if !component(shot) {
            return vec![];
        }
        let mut found = BTreeMap::new();
        let base = format!("shots/{shot}");
        for parent in [format!("{base}/frames"), base] {
            let Ok(dir) = self.media(&parent).and_then(|p| Ok(fs::read_dir(p)?)) else {
                continue;
            };
            let mut paths = Vec::new();
            for entry in dir.flatten() {
                let Ok(name) = entry.file_name().into_string() else {
                    continue;
                };
                if name.starts_with('.') || name == "frames" || !component(&name) {
                    continue;
                }
                let Ok(ty) = entry.file_type() else { continue };
                if !ty.is_dir() && extension(&name).is_empty() {
                    continue;
                }
                paths.push(format!("{parent}/{name}"));
            }
            paths.sort();
            for path in paths {
                if let Ok(d) = self.probe(t, shot, None, &path, true) {
                    found.entry(d.take.clone()).or_insert(d);
                }
            }
        }
        found.into_values().collect()
    }

    fn disk(&self, t: &Timeline, filter: Option<&str>) -> Result<Vec<DiskTake>> {
        if let Some(id) = filter {
            return Ok(self.candidates(t, id));
        }
        let Ok(dir) = self.media("shots").and_then(|p| Ok(fs::read_dir(p)?)) else {
            return Ok(vec![]);
        };
        let mut ids = Vec::new();
        for entry in dir.flatten() {
            let Ok(id) = entry.file_name().into_string() else {
                continue;
            };
            if !id.starts_with('.')
                && component(&id)
                && entry.file_type().is_ok_and(|ty| ty.is_dir())
            {
                ids.push(id);
            }
        }
        ids.sort();
        // Bound parallelism across directories, never per-frame. One small
        // cut stays on the caller; larger shoots return in stable shot order.
        let workers = if ids.len() < 8 {
            1
        } else {
            crate::parallel::workers(0).min(4)
        };
        let rows = crate::parallel::map(ids.len(), workers, |i| Ok(self.candidates(t, &ids[i])))?;
        Ok(rows.into_iter().flatten().collect())
    }

    pub(crate) fn awareness(&self, t: &Timeline, filter: Option<&str>) -> Result<Value> {
        let mut shots = json!({});
        for (id, s) in &t.shots {
            if filter.is_some_and(|f| f != id) {
                continue;
            }
            let need = required(t, id)?;
            let mut takes = json!({});
            for (name, take) in &s.takes {
                let [a, b] = take.available;
                takes[name] = json!({"frames":b.abs_diff(a),"available":[a,b],"complete":alignment([a,b],need,s.takes.get(&s.pick)).is_some()});
            }
            shots[id] = json!({"pick":s.pick,"takes":takes});
        }
        for d in self.disk(t, filter)? {
            let row = &mut shots[&d.shot];
            if row.is_null() {
                *row = json!({"pick":null,"takes":{}});
            }
            if d.registered {
                row["takes"][&d.take]["mtime_ms"] = json!(d.mtime_ms);
            } else {
                row["unregistered"][&d.take] = json!({"frames":d.frames,"available":d.available,"complete":d.complete,"contiguous":d.contiguous,"mtime_ms":d.mtime_ms});
            }
        }
        Ok(shots)
    }
}

/// Scan the canonical shots tree, including shots awaiting their first
/// registration. Image sequences require no pixel reads.
pub fn discover_takes(project_root: &Path, project: &Timeline) -> Result<Vec<DiskTake>> {
    let p = Project::open(project_root)?;
    p.disk(project, None)
}

impl Project {
    pub(crate) fn sync_takes(&self, latest: bool, expected: Option<u64>) -> Result<Value> {
        use crate::Op;
        loop {
            let t = self.snapshot()?;
            ensure!(
                expected.is_none_or(|v| v == t.revision),
                "REV_CONFLICT: current {}",
                t.revision
            );
            let disk = discover_takes(self.directory(), &t)?;
            // Only import unknown names on a normal sync. With --pick-latest,
            // verify the winner's bytes too: the current delivery may be ~2,
            // while the original unsuffixed take is still selected.
            let mut winners = BTreeMap::new();
            if latest {
                for d in disk.iter().filter(|d| d.complete) {
                    let winner = winners.entry(&d.shot).or_insert(d);
                    if (d.mtime_ms, &d.take) > (winner.mtime_ms, &winner.take) {
                        *winner = d;
                    }
                }
            }
            let chosen = |d: &DiskTake| winners.get(&d.shot).is_some_and(|w| w.path == d.path);
            let new: Vec<_> = disk
                .iter()
                .filter(|d| d.complete && (!d.registered || chosen(d)))
                .collect();
            let workers = crate::parallel::workers(u64::from(t.canvas[0]) * u64::from(t.canvas[1]));
            let sealed = crate::parallel::map(new.len(), workers, |i| {
                let d = new[i];
                Ok(self.read_delivery(&d.path).and_then(|_delivery| {
                    ensure!(
                        !self.degraded_marker(&d.path)?.try_exists()?,
                        "stale source; render the canonical shot before syncing"
                    );
                    let current = self.probe(&t, &d.shot, None, &d.path, false)?;
                    ensure!(
                        current.complete && current.available == d.available,
                        "delivery changed"
                    );
                    self.seal_disk(&current, t.canvas)
                }))
            })?;
            let mut ops = Vec::new();
            let mut skipped = Vec::new();
            let mut registered = 0;
            let mut shots = t.shots.clone();
            for (d, result) in new.into_iter().zip(sealed) {
                let media = match result {
                    Ok(media) => media,
                    Err(e) => {
                        skipped.push(json!({"path":d.path,"error":e.to_string()}));
                        continue;
                    }
                };
                let (take, add) = version(shots.get(&d.shot), Some(&d.take), &media)?;
                let shot = shots.entry(d.shot.clone()).or_insert_with(|| Shot {
                    pick: take.clone(),
                    takes: BTreeMap::new(),
                });
                if add {
                    shot.takes.insert(take.clone(), media.clone());
                    registered += 1;
                    ops.push(Op::Add {
                        shot: d.shot.clone(),
                        take: take.clone(),
                        media,
                    });
                }
                if chosen(d) && shot.pick != take {
                    ops.push(Op::Pick {
                        shot: d.shot.clone(),
                        take,
                    });
                }
            }
            let changes = ops.len();
            if changes == 0 || self.auto_apply(t.revision, ops)? {
                return Ok(
                    json!({"revision":t.revision+u64::from(changes>0),"changes":changes,
                    "discovered":disk.len(),"registered":registered,"picked":changes-registered,
                    "incomplete":disk.iter().filter(|d|!d.complete).count(),"skipped":skipped}),
                );
            }
        }
    }
}
