//! Portable catalog. `project.json` names immutable metadata pages by BLAKE3.
//! Timelines hold only placements and per-cut pick overrides; every cut sees
//! the same scene, media and take registry.
use crate::{
    mix::{Role, Stem},
    time::Rate,
    *,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::{collections::BTreeMap, path::PathBuf};

pub type Pages = BTreeMap<String, String>;

// A head can refer to the same large page many times. Bound total decoded
// input as well as individual files when resolving cuts and their shots.
const CATALOG_LIMIT: usize = 128 << 20;

fn page_limit(kind: &str) -> usize {
    match kind {
        "reels" | "rasters" => 256 << 20,
        "media" => 1 << 20,
        _ => 32 << 20,
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Catalog {
    pub active: String,
    pub scenes: Pages,
    pub media: Pages,
    pub shots: Pages,
    pub timelines: Pages,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RenderSettings {
    pub engine: String,
    pub samples: u32,
    pub canvas: [u32; 2],
    pub rate: Rate,
    pub device: String,
}
impl Default for RenderSettings {
    fn default() -> Self {
        Self {
            engine: "CYCLES".into(),
            samples: 64,
            canvas: [1920, 1080],
            rate: Rate::default(),
            device: "AUTO".into(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scene {
    pub origin: String,
    pub blend: Blob,
    pub revision: u64,
    pub scene: String,
    pub camera: String,
    pub available: [i32; 2],
    pub settings: RenderSettings,
    /// Pin exact bin revisions, including textures and references.
    pub dependencies: Pages,
}

pub(crate) fn valid_id(id: &str) -> Result<()> {
    ensure!(
        !id.trim().is_empty() && id.len() <= 256 && !id.chars().any(char::is_control),
        "invalid project ID"
    );
    Ok(())
}

impl Project {
    fn page_path(&self, kind: &str, hash: &str) -> Result<PathBuf> {
        ensure!(
            hash.len() == 64 && hash.bytes().all(|c| c.is_ascii_hexdigit()),
            "invalid page digest"
        );
        let dir = self.root.join("history").join(kind);
        self.local(if kind == "timelines" {
            dir.join(hash).join("timeline.json")
        } else {
            dir.join(format!("{hash}.json"))
        })
    }

    pub(crate) fn put_page(&self, kind: &str, value: &impl Serialize) -> Result<String> {
        self.write_page(kind, value, &mut page_limit(kind))
    }

    fn write_page(
        &self,
        kind: &str,
        value: &impl Serialize,
        remaining: &mut usize,
    ) -> Result<String> {
        let data = serde_json::to_vec(value)?;
        ensure!(
            data.len() <= page_limit(kind).min(*remaining),
            "{kind} page exceeds byte limit"
        );
        *remaining -= data.len();
        let id = blake3::hash(&data).to_hex().to_string();
        let path = self.page_path(kind, &id)?;
        if !path.try_exists()? {
            ba_frames::atomic(&path, &data)?;
            if kind == "timelines" {
                // Also persist the new hash directory entry, not just its file.
                ba_frames::sync_dir(&self.root.join("history/timelines"))?;
            }
        } else {
            ensure!(
                self.read_local(&path, data.len())? == data,
                "damaged {kind} page {id}"
            );
        }
        Ok(id)
    }

    pub(crate) fn get_page<T: DeserializeOwned>(&self, kind: &str, id: &str) -> Result<T> {
        self.read_page(kind, id, &mut page_limit(kind))
    }

    fn read_page<T: DeserializeOwned>(
        &self,
        kind: &str,
        id: &str,
        remaining: &mut usize,
    ) -> Result<T> {
        let bytes =
            self.read_local(&self.page_path(kind, id)?, page_limit(kind).min(*remaining))?;
        *remaining -= bytes.len();
        ensure!(
            blake3::hash(&bytes).to_hex().as_str() == id,
            "damaged {kind} page {id}"
        );
        Ok(serde_json::from_slice(&bytes)?)
    }

    pub fn asset(&self, id: &str) -> Result<Asset> {
        self.get_page(
            "media",
            self.catalog()?.media.get(id).context("unknown media")?,
        )
    }
    pub fn scene(&self, id: &str) -> Result<Scene> {
        self.get_page(
            "scenes",
            self.catalog()?.scenes.get(id).context("unknown scene")?,
        )
    }
    /// Follow the registration consumed by a take even if the scene has since advanced.
    pub fn take_scene(&self, take: &Take) -> Result<Option<Scene>> {
        take.scene_hash
            .as_deref()
            .map(|h| self.get_page("scenes", h))
            .transpose()
    }
    /// Resolve pinned external inputs, never the bin's latest versions.
    pub fn scene_inputs(&self, scene: &Scene) -> Result<BTreeMap<String, Asset>> {
        scene
            .dependencies
            .iter()
            .map(|(id, h)| Ok((id.clone(), self.get_page("media", h)?)))
            .collect()
    }
    pub(crate) fn resolve(&self, index: &Catalog, name: &str, revision: u64) -> Result<Timeline> {
        let mut remaining = CATALOG_LIMIT;
        let mut t: Timeline = self.read_page(
            "timelines",
            index.timelines.get(name).context("unknown timeline")?,
            &mut remaining,
        )?;
        t.name = name.to_owned();
        materialize(t, self.load_shots(index, &mut remaining)?, revision)
    }

    fn load_shots(&self, index: &Catalog, remaining: &mut usize) -> Result<BTreeMap<String, Shot>> {
        index
            .shots
            .iter()
            .map(|(id, hash)| Ok((id.clone(), self.read_page("shots", hash, remaining)?)))
            .collect()
    }

    fn pin_take(&self, index: &Catalog, take: &mut Take, size: [u32; 2]) -> Result<()> {
        let [a, b] = take.available;
        ensure!(
            a < b && i64::from(b) - i64::from(a) <= 1_000_000,
            "take frame limit"
        );
        if let Some(name) = &take.scene {
            let id = index
                .scenes
                .get(name)
                .context("unknown scene registration")?;
            ensure!(
                take.scene_hash.as_ref().is_none_or(|h| h == id),
                "stale scene registration"
            );
            let scene: Scene = self.get_page("scenes", id)?;
            ensure!(
                scene.available[0] <= a && b <= scene.available[1] && scene.settings.canvas == size,
                "take outside registered scene raster or handles"
            );
            take.scene_hash = Some(id.clone());
        }
        if let Source::Image { media, asset_hash } = &mut take.source {
            let id = index.media.get(media).context("missing bin image")?;
            let asset: Asset = self.get_page("media", id)?;
            ensure!(
                matches!(
                    asset.kind,
                    MediaKind::Image | MediaKind::Title | MediaKind::Texture
                ) && (asset_hash.is_empty() || asset_hash == id),
                "invalid bin image"
            );
            asset_hash.clone_from(id);
        }
        self.seal_reel(size, take)?;
        if matches!(take.source, Source::RasterReel { .. }) {
            self.raster_blobs(take)?;
        } else {
            self.seal_raster(take)?;
        }
        if let Source::Reel { index } = &take.source {
            self.get_page::<reel::Reel>("reels", index)?
                .validate([a, b], size)?;
        }
        Ok(())
    }

    fn pin_stem(&self, index: &mut Catalog, s: &mut Stem, revision: u64) -> Result<()> {
        let id = if let Some(id) = &s.media {
            id.clone()
        } else {
            // A copied arrangement may still play this stem's previous
            // source. Only an explicit media.set may advance a shared ID.
            let base = format!("stem:{}", s.id);
            let mut id = base.clone();
            let mut suffix = 1;
            while index.media.contains_key(&id) {
                id = format!("{base}:{suffix}");
                suffix += 1;
            }
            let kind = match s.role {
                Role::Dialogue => MediaKind::Dialogue,
                Role::Music => MediaKind::Music,
                Role::Sfx => MediaKind::Sfx,
                Role::Ambience => MediaKind::Ambience,
            };
            self.register_asset(index, &id, kind, &s.source, revision)?;
            id
        };
        let asset: Asset = self.get_page(
            "media",
            index.media.get(&id).context("unknown audio asset")?,
        )?;
        ensure!(
            s.sha256.is_empty() || s.sha256 == asset.blob.sha256,
            "stale stem digest"
        );
        bind(s, &id, &asset)
    }

    fn register_asset(
        &self,
        index: &mut Catalog,
        id: &str,
        kind: MediaKind,
        path: &str,
        revision: u64,
    ) -> Result<Asset> {
        valid_id(id)?;
        let blob = self.ingest(path)?;
        let file = self.media(&blob.path)?;
        let duration_samples = match kind {
            MediaKind::Music | MediaKind::Dialogue | MediaKind::Sfx | MediaKind::Ambience => {
                Some(ingest::length(self, &file, &blob.sha256)?)
            }
            MediaKind::Video => Some(mp4::inspect(&file)?.audio_samples),
            _ => None,
        };
        let asset = Asset {
            origin: path.into(),
            blob,
            duration_samples,
            kind,
            revision,
        };
        index
            .media
            .insert(id.into(), self.put_page("media", &asset)?);
        Ok(asset)
    }

    pub(crate) fn initial(&self, mut t: Timeline) -> Result<Catalog> {
        let mut index = Catalog {
            active: "main".into(),
            ..Default::default()
        };
        // Only independent, newly named assets may be prepared out of
        // order. References and generated-name collisions observe the
        // original left-to-right catalog (including suffix assignment).
        let mut ids = std::collections::BTreeSet::new();
        if t.stems.len() > 1
            && t.stems
                .iter()
                .all(|s| s.media.is_none() && ids.insert(&s.id))
        {
            let pinned =
                crate::parallel::map(t.stems.len(), crate::parallel::workers(0).min(8), |i| {
                    let mut stem = t.stems[i].clone();
                    let mut local = Catalog::default();
                    self.pin_stem(&mut local, &mut stem, 0)?;
                    Ok((stem, local.media))
                })?;
            for (slot, (stem, media)) in t.stems.iter_mut().zip(pinned) {
                *slot = stem;
                index.media.extend(media);
            }
        } else {
            for s in &mut t.stems {
                self.pin_stem(&mut index, s, 0)?;
            }
        }
        let mut shots = std::mem::take(&mut t.shots);
        for shot in shots.values_mut() {
            for take in shot.takes.values_mut() {
                self.pin_take(&index, take, t.canvas)?;
            }
        }
        self.persist(index, shots, BTreeMap::from([("main".into(), t)]), 0)
    }

    /// Only an actual content edit resolves and revalidates placements.
    /// Undo/redo and named snapshots operate directly on catalog references.
    pub(crate) fn edit(
        &self,
        old: &Catalog,
        rev: u64,
        ops: &mut Vec<Op>,
        local_imports: bool,
    ) -> Result<Catalog> {
        let mut index = old.clone();
        ensure!(
            old.timelines.contains_key(&old.active),
            "unknown active timeline"
        );
        let mut remaining = CATALOG_LIMIT;
        let mut shots = self.load_shots(old, &mut remaining)?;
        let mut cuts: BTreeMap<String, Timeline> = old
            .timelines
            .iter()
            .map(|(id, key)| {
                Ok((
                    id.clone(),
                    self.read_page("timelines", key, &mut remaining)?,
                ))
            })
            .collect::<Result<_>>()?;
        let mut new_notes = Vec::new();
        for mut op in std::mem::take(ops) {
            let active = cuts
                .get_mut(&index.active)
                .context("missing active timeline")?;
            match &mut op {
                Op::Path(input) => {
                    ensure!(local_imports, "expected a resolved take");
                    self.import_path(input, active, &mut shots, ops)?;
                    continue;
                }
                Op::Media { id, kind, path } => {
                    let asset = self.register_asset(&mut index, id, *kind, path, rev)?;
                    if matches!(
                        kind,
                        MediaKind::Image | MediaKind::Title | MediaKind::Texture
                    ) {
                        // A bin update advances only placements using this image on
                        // this cut. Other cuts keep their pinned asset revisions.
                        for (shot, slot) in &mut shots {
                            let pick = active.picks.get(shot).unwrap_or(&slot.pick);
                            let mut media = slot.takes[pick].clone();
                            if let Source::Image {
                                media: source,
                                asset_hash,
                            } = &mut media.source
                                && source == id
                                && self.get_page::<Asset>("media", asset_hash)?.blob != asset.blob
                            {
                                asset_hash.clone_from(&index.media[id]);
                                let (name, _) = crate::takes::version(Some(slot), None, &media)?;
                                slot.takes.insert(name.clone(), media);
                                active.picks.insert(shot.clone(), name);
                            }
                        }
                    }
                    for stem in cuts
                        .values_mut()
                        .flat_map(|t| &mut t.stems)
                        .filter(|s| s.media.as_ref() == Some(id))
                    {
                        bind(stem, id, &asset)?;
                    }
                }
                Op::Scene {
                    id,
                    path,
                    scene,
                    camera,
                    available,
                    settings,
                    dependencies,
                } => {
                    for id in [id.as_str(), scene.as_str(), camera.as_str()] {
                        valid_id(id)?;
                    }
                    settings.rate.validate()?;
                    ensure!(
                        path.to_lowercase().ends_with(".blend")
                            && available[0] < available[1]
                            && settings.samples > 0
                            && settings.canvas.iter().all(|n| (4..=16384).contains(n))
                            && !settings.engine.is_empty()
                            && !settings.device.is_empty(),
                        "invalid scene source"
                    );
                    let pins = dependencies
                        .iter()
                        .map(|d| {
                            Ok((
                                d.clone(),
                                index
                                    .media
                                    .get(d)
                                    .context("unknown scene dependency")?
                                    .clone(),
                            ))
                        })
                        .collect::<Result<_>>()?;
                    let source = Scene {
                        origin: path.clone(),
                        blend: self.ingest(path)?,
                        revision: rev,
                        scene: scene.clone(),
                        camera: camera.clone(),
                        available: *available,
                        settings: settings.clone(),
                        dependencies: pins,
                    };
                    index
                        .scenes
                        .insert(id.clone(), self.put_page("scenes", &source)?);
                }
                Op::TimelineAdd { id, copy_from } => {
                    valid_id(id)?;
                    ensure!(!cuts.contains_key(id), "timeline already exists");
                    let cut = if let Some(src) = copy_from {
                        cuts.get(src).context("unknown timeline to copy")?.clone()
                    } else {
                        let current = &cuts[&index.active];
                        Timeline {
                            canvas: current.canvas,
                            rate: current.rate,
                            ..Default::default()
                        }
                    };
                    cuts.insert(id.clone(), cut);
                }
                Op::Select { id } => {
                    ensure!(cuts.contains_key(id), "unknown timeline");
                    index.active.clone_from(id);
                }
                Op::RemoveTimeline { id } => {
                    ensure!(
                        *id != index.active && cuts.remove(id).is_some(),
                        "select another timeline before removing this cut"
                    );
                }
                Op::Add { shot, take, media } => {
                    valid_id(shot)?;
                    valid_id(take)?;
                    let slot = shots.entry(shot.clone()).or_insert_with(|| Shot {
                        pick: take.clone(),
                        takes: BTreeMap::new(),
                    });
                    ensure!(!slot.takes.contains_key(take), "take {take} already sealed");
                    self.pin_take(&index, media, cuts[&index.active].canvas)?;
                    slot.takes.insert(take.clone(), media.clone());
                }
                Op::Pick { shot, take } => {
                    if !shots.get(shot).is_some_and(|s| s.takes.contains_key(take)) {
                        // Paired clients can only pick already published takes.
                        ensure!(local_imports, "unknown take {shot}/{take}");
                        let path = self
                            .find_take(shot, take)
                            .with_context(|| format!("unknown take {shot}/{take}"))?;
                        self.import_path(
                            &PathOp::Pick {
                                shot: shot.clone(),
                                take: Some(take.clone()),
                                path,
                            },
                            active,
                            &mut shots,
                            ops,
                        )?;
                        continue;
                    }
                    crate::takes::pick(active, shot, take, &shots[shot], ops)?;
                }
                Op::Retake { shot, flagged } => {
                    let cut = cuts
                        .get_mut(&index.active)
                        .context("unknown active timeline")?;
                    retake(cut, &shots, shot, *flagged, rev)?;
                }
                Op::Note {
                    id,
                    record_frame,
                    text,
                } => {
                    ensure!(!id.starts_with("retake:"), "reserved retake note ID");
                    if !old.timelines.contains_key(&index.active) {
                        // There is no previous review frame for a cut being
                        // created in this batch. Anchor it to the final cut.
                        new_notes.push((
                            index.active.clone(),
                            id.clone(),
                            *record_frame,
                            text.clone(),
                        ));
                        continue;
                    }
                    let before = self.resolve(old, &index.active, rev - 1)?;
                    cuts.get_mut(&index.active)
                        .unwrap()
                        .notes
                        .push(before.anchor(id.clone(), *record_frame, text.clone())?);
                }
                _ => {
                    if let Op::Stem { stem } = &mut op {
                        self.pin_stem(&mut index, stem, rev)?;
                    }
                    project::change(cuts.get_mut(&index.active).unwrap(), op.clone())?;
                }
            }
            ops.push(op);
        }
        for (name, id, frame, text) in new_notes {
            let t = cuts
                .get_mut(&name)
                .context("reviewed timeline was removed")?;
            let final_cut = materialize(t.clone(), shots.clone(), rev)?;
            t.notes.push(final_cut.anchor(id, frame, text)?);
        }
        self.persist(index, shots, cuts, rev)
    }

    fn persist(
        &self,
        mut index: Catalog,
        shots: BTreeMap<String, Shot>,
        mut cuts: BTreeMap<String, Timeline>,
        revision: u64,
    ) -> Result<Catalog> {
        let mut remaining = CATALOG_LIMIT;
        for (id, s) in &shots {
            index
                .shots
                .insert(id.clone(), self.write_page("shots", s, &mut remaining)?);
        }
        index.timelines.clear();
        for (name, t) in &mut cuts {
            t.revision = 0;
            t.overlays.sort_by(|a, b| (a.z, &a.id).cmp(&(b.z, &b.id)));
            materialize(t.clone(), shots.clone(), revision)?;
            for layer in &t.overlays {
                layer.check_paths(self)?;
            }
            index.timelines.insert(
                name.clone(),
                self.write_page("timelines", t, &mut remaining)?,
            );
        }
        Ok(index)
    }
}

/// One marker per shot on this cut. Preserve the original review anchor
/// across repeated sets, subsequent picks and changes to the placement.
fn retake(
    cut: &mut Timeline,
    shots: &BTreeMap<String, Shot>,
    shot: &str,
    flagged: bool,
    rev: u64,
) -> Result<()> {
    valid_id(shot)?;
    let registered = shots.get(shot).context("unknown retake shot")?;
    let id = format!("retake:{shot}");
    if let Some(i) = cut.notes.iter().position(|n| n.id == id) {
        let note = &cut.notes[i];
        ensure!(
            note.shot == shot && note.text == "Retake",
            "retake note ID in use"
        );
        if !flagged {
            cut.notes.remove(i);
        }
    } else if flagged {
        let pick = cut.picks.get(shot).unwrap_or(&registered.pick);
        let take = registered.takes.get(pick).context("unknown retake pick")?;
        // The shot registry includes unplaced shots, which have no record
        // frame. Keep these markers out of every frame-window query.
        let (record_frame, source_frame) =
            if let Some(clip) = cut.clips.iter().find(|c| c.shot == shot) {
                (clip.at[0], clip.source_at(clip.at[0])?)
            } else {
                (u32::MAX, take.available[0])
            };
        cut.notes.push(Note {
            id,
            rev,
            shot: shot.into(),
            take_hash: take.digest()?,
            record_frame,
            source_frame,
            text: "Retake".into(),
        });
    }
    Ok(())
}

fn bind(s: &mut Stem, id: &str, a: &Asset) -> Result<()> {
    ensure!(
        matches!(
            a.kind,
            MediaKind::Music | MediaKind::Dialogue | MediaKind::Sfx | MediaKind::Ambience
        ),
        "stem requires audio"
    );
    let remaining = a
        .duration_samples
        .context("unknown audio length")?
        .checked_sub(s.source_in)
        .context("audio in-point past end")?;
    if s.samples == 0 {
        s.samples = remaining;
    }
    ensure!(
        s.samples <= remaining,
        "insufficient sound handles for {}",
        s.id
    );
    s.media = Some(id.to_owned());
    s.source.clone_from(&a.blob.path);
    s.sha256.clone_from(&a.blob.sha256);
    Ok(())
}

fn materialize(
    mut t: Timeline,
    mut shots: BTreeMap<String, Shot>,
    revision: u64,
) -> Result<Timeline> {
    for (id, pick) in &t.picks {
        shots
            .get_mut(id)
            .context("unknown shot pick")?
            .pick
            .clone_from(pick);
    }
    t.shots = shots;
    t.revision = revision;
    t.validate()?;
    Ok(t)
}
