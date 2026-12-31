//! Compile to independent video packet runs and one sample-clocked soundtrack.
//! A build owns an immutable revision. Only the final pointer replacement
//! needs to contend with other writers.
use crate::{
    evidence::{PeakLevel, Sheets, ThumbPage},
    meter::{Alignment, Meter},
    mp4::Timing,
    picture::Cut,
    sound, *,
};
use anyhow::{Context, Result, bail, ensure};
use ba_data_abi::frames::{Report, Versions, file_hash, json, key};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BeatCheck {
    pub id: String,
    pub sample: i64,
    pub frame: i64,
    pub residual: i64,
    pub locked: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Qa {
    pub timing: Timing,
    pub decoded_frames: u32,
    pub black_frames: Vec<u32>,
    pub decoded_sound: Meter,
    /// None = ambiguous or silent, never a fabricated zero.
    pub alignment: Vec<Alignment>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Movie {
    pub profile: Profile,
    pub file: String,
    pub blake3: String,
    pub sha256: String,
    pub bytes: u64,
    pub segments: Vec<Segment>,
    pub qa: Qa,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Build {
    pub revision: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overlay_hash: Option<String>,
    pub root: String,
    pub timeline: String,
    pub generation: String,
    pub sources: BTreeMap<String, Report>,
    pub movies: Vec<Movie>,
    pub sound: SoundProof,
    pub remixed: Vec<[u64; 2]>,
    pub aac_encoded: bool,
    pub beats: Vec<BeatCheck>,
    pub cuts: Vec<u32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Current {
    revision: u64,
    generation: String,
    proof: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MediaIndex {
    pub revision: u64,
    pub generation: String,
    pub media_id: String,
    pub movie: PathBuf,
    pub timing: Timing,
    pub thumbnail_pages: Vec<ThumbPage>,
    pub peak_levels: Vec<PeakLevel>,
    pub directory: PathBuf,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Sheet {
    pub revision: u64,
    pub generation: String,
    pub directory: PathBuf,
    pub sheets: Sheets,
}

// The proof already names every GOP, but the final PCM print does not
// name intermediate FX checkpoints. Bind those to the exact verified
// proof, codec and resolved source receipts in a disposable sidecar.
#[derive(Serialize, Deserialize)]
struct Dependencies(Vec<(String, String)>);

enum Reuse {
    Current(Build),
    Staged(Build, Dependencies),
}

impl cache::Payload for Dependencies {
    fn pack(&self) -> Result<Vec<u8>> {
        Ok(serde_json::to_vec(self)?)
    }
    fn unpack(bytes: &[u8]) -> Result<Self> {
        Ok(serde_json::from_slice(bytes)?)
    }
}

impl cache::Payload for Versions {
    fn pack(&self) -> Result<Vec<u8>> {
        Ok(self.snapshot())
    }
    fn unpack(data: &[u8]) -> Result<Self> {
        Self::restore(data)
    }
}

fn versions_key(proof: &str) -> Result<String> {
    key("validated-files:v1", &(codec::identity()?, proof))
}

fn verified_key(proof: &str, pictures: &str) -> Result<String> {
    key("verified-build:v3", &(codec::identity()?, proof, pictures))
}

fn decode_movie(
    t: &Timeline,
    path: &Path,
    profile: Profile,
    segments: &[Segment],
    samples: usize,
) -> Result<(Qa, Vec<f32>)> {
    let v = profile.video(t);
    let timing = mp4::inspect(path)?;
    ensure!(
        timing.audio_samples == samples as u64
            && timing.priming > 0
            && timing.frames == t.end()
            && timing.size == v.size
            && timing.video_timescale == t.rate.num
            && timing.frame_delta == t.rate.den
            && timing
                .keyframes
                .iter()
                .copied()
                .eq(segments.iter().map(|s| s.at[0])),
        "unexpected MP4 timing, raster, priming or random access points"
    );
    let mut black_frames = Vec::new();
    let mut decoded_frames = 0;
    let decoded = codec::decode_black(path, v, t.end(), samples, |f, black| {
        if black {
            black_frames.push(f);
        }
        decoded_frames += 1;
    })?;
    let decoded_sound = meter::measure(&decoded)?;
    Ok((
        Qa {
            timing,
            decoded_frames,
            black_frames,
            decoded_sound,
            alignment: vec![],
        },
        decoded,
    ))
}

fn aligned((mut qa, decoded): (Qa, Vec<f32>), reference: &[f32]) -> Result<Qa> {
    qa.alignment = meter::alignment(reference, &decoded)?;
    for a in &qa.alignment {
        if let Some(lag) = a.lag_samples {
            ensure!(lag == 0, "decoded AAC lags {lag} samples at {}", a.at);
        }
    }
    Ok(qa)
}

fn beats(t: &Timeline) -> Result<Vec<BeatCheck>> {
    let locked: BTreeSet<_> = t.clips.iter().filter_map(|c| c.beat.as_ref()).collect();
    t.beats
        .iter()
        .map(|b| {
            Ok(BeatCheck {
                id: b.id.clone(),
                sample: b.sample,
                frame: t.rate.nearest_frame(b.sample)?,
                residual: t.rate.residual(b.sample)?,
                locked: locked.contains(&b.id),
            })
        })
        .collect()
}

impl Project {
    pub fn build(&self, expected_revision: Option<u64>) -> Result<Build> {
        self.build_with_progress(expected_revision, |_| Ok(()))
    }

    /// Report stage progress in thousandths. Returning an error cancels the
    /// build. Before publishing, a checkpoint runs under the lease, so the
    /// callback must not reenter the project. Only success means completion.
    pub fn build_with_progress(
        &self,
        expected_revision: Option<u64>,
        progress: impl FnMut(u32) -> Result<()>,
    ) -> Result<Build> {
        self.build_inner(
            expected_revision,
            |_, run, _| {
                bail!("missing scene frames {run:?}; render this take to the shared frame store")
            },
            progress,
        )
    }

    /// A host may supply a renderer for sealed scene misses. It receives the
    /// same fresh staging contract as `render.sequence`, once per dirty run.
    pub fn build_with(
        &self,
        expected_revision: Option<u64>,
        render: impl FnMut(&ba_data_abi::frames::Frozen, &[i32], &Path) -> Result<()>,
    ) -> Result<Build> {
        self.build_inner(expected_revision, render, |_| Ok(()))
    }

    fn build_inner(
        &self,
        expected_revision: Option<u64>,
        mut render: impl FnMut(&ba_data_abi::frames::Frozen, &[i32], &Path) -> Result<()>,
        mut progress: impl FnMut(u32) -> Result<()>,
    ) -> Result<Build> {
        let head = self.summary()?;
        let t = self.resolve(&head.catalog, &head.catalog.active, head.revision)?;
        ensure!(
            expected_revision.is_none_or(|rev| rev == t.revision),
            "REV_CONFLICT: current {}",
            t.revision
        );
        ensure!(t.end() > 0, "empty cut");
        progress(100)?;
        let root = &head.root;
        let masters = self.root.join("masters");
        fs::create_dir_all(&masters)?;
        let stage = tempfile::Builder::new()
            .prefix(".build-")
            .tempdir_in(&masters)?;
        // The nonce belongs only to publication. A damaged old generation
        // can be replaced without ever writing through a reader's open file.
        let generation = key("generation:v1", &(&root, stage.path().file_name()))?;
        codec::identity()?;
        let previous = self.read_proof(&head, &t).ok();
        let versions = previous
            .as_ref()
            .and_then(|(_, _, proof)| {
                let id = versions_key(proof).ok()?;
                cache::cached::<Versions>(&self.state, &id, || bail!("no validation set"))
                    .ok()
                    .map(|hit| hit.value)
            })
            .unwrap_or_default();
        progress(200)?;
        let cut = Cut::resolve(self, &t, &mut render, false, &versions)?;
        let pictures = cut.fingerprint()?;
        let (mut build, deps) = match previous.context("no prior generation").and_then(|prior| {
            self.reuse(prior, &t, &pictures, &cut.sources, stage.path(), &versions)
        }) {
            Ok(Reuse::Current(build)) => {
                progress(990)?;
                return Ok(build);
            }
            Ok(Reuse::Staged(build, deps)) => (build, deps),
            // Missing, old-version or changed artifacts must go through the
            // normal repair, mux, full decode and calibration path.
            Err(_) => {
                let (b, deps) =
                    self.compile_movies(&head, &t, &cut, stage.path(), &mut progress)?;
                progress(850)?;
                self.check_dependencies(&t, &b, &deps, &versions)?;
                (b, deps)
            }
        };
        progress(900)?;
        for m in &build.movies {
            versions.published(
                &stage.path().join(&m.file),
                &masters.join(&generation).join(&m.file),
                &m.blake3,
            );
        }
        build.sources = cut.sources;
        build.generation = generation.clone();
        let proof = stage.path().join("proof.json");
        json(&proof, &build)?;
        let current = Current {
            revision: t.revision,
            generation: generation.clone(),
            proof: file_hash(&proof)?,
        };
        let id = verified_key(&current.proof, &pictures)?;
        cache::cached(&self.state, &id, || Ok(deps))?;
        cache::cached(&self.state, &versions_key(&current.proof)?, || Ok(versions))?;
        self.promote(&t, || {
            progress(990)?;
            fs::rename(stage.path(), masters.join(&generation))?;
            ba_data_abi::frames::sync_dir(&masters)?;
            json(&masters.join("current.json"), &current)
        })?;
        Ok(build)
    }

    fn compile_movies(
        &self,
        head: &Summary,
        t: &Timeline,
        cut: &Cut<'_>,
        stage: &Path,
        progress: &mut impl FnMut(u32) -> Result<()>,
    ) -> Result<(Build, Dependencies)> {
        progress(250)?;
        let mut calibration = master::Calibration::default();
        let (mut sound, first) = std::thread::scope(|scope| -> Result<_> {
            let mix = scope.spawn(|| sound::render(self, t, calibration));
            let first = cut.playlist(t.profiles[0].video(t))?;
            Ok((mix.join().unwrap()?, first))
        })?;
        let mut first = Some(first);
        let mut movies = Vec::new();
        for (i, &profile) in t.profiles.iter().enumerate() {
            // Split 250..850 evenly across profiles: encode, mux, QA, hash.
            let mut phase =
                |step: usize| progress(250 + ((4 * i + step) * 150 / t.profiles.len()) as u32);
            let v = profile.video(t);
            let (playlist, segments) = match first.take() {
                Some(first) => first,
                None => {
                    phase(0)?;
                    cut.playlist(v)?
                }
            };
            let file = format!("{}.mp4", profile.name());
            let path = stage.join(&file);
            // Calibrate against the actual delivery codec, not a predicted
            // AAC overshoot. Only the first profile can change the print.
            let mut attempts = 0;
            phase(1)?;
            let qa = loop {
                codec::mux(&path, v, &playlist, &sound.audio, t.samples()?)?;
                phase(2)?;
                let qa = aligned(
                    decode_movie(t, &path, profile, &segments, sound.pcm.len() / 2)?,
                    &sound.pcm,
                )?;
                if !calibration.adjust(&qa.decoded_sound, &t.mastering)? {
                    break qa;
                }
                ensure!(
                    movies.is_empty() && attempts < 4,
                    "decoded AAC misses targets: {:?} LUFS, {:?} dBTP",
                    qa.decoded_sound.lufs,
                    qa.decoded_sound.true_peak_dbtp
                );
                attempts += 1;
                phase(2)?;
                let mut retry = sound::render(self, t, calibration)?;
                retry.remixed = sound.remixed;
                sound = retry;
            };
            drop(playlist);
            phase(3)?;
            fs::OpenOptions::new().write(true).open(&path)?.sync_all()?;
            let (blake3, sha256, bytes) = blob::digest(&path)?;
            movies.push(Movie {
                profile,
                file,
                blake3,
                sha256,
                bytes,
                segments,
                qa,
            });
        }
        let build = Build {
            revision: t.revision,
            overlay_hash: cut.overlay_hash()?,
            root: head.root.clone(),
            timeline: head.catalog.active.clone(),
            generation: String::new(),
            sources: BTreeMap::new(),
            movies,
            sound: sound.proof,
            remixed: sound.remixed,
            aac_encoded: sound.encoded,
            beats: beats(t)?,
            cuts: t.clips.iter().skip(1).map(|c| c.at[0]).collect(),
        };
        Ok((build, Dependencies(sound.artifacts)))
    }

    fn read_proof(&self, head: &Summary, t: &Timeline) -> Result<(Build, PathBuf, String)> {
        let masters = self.root.join("masters");
        let current: Current = project::load(&masters.join("current.json"))?;
        self.proof_for(head, t, current)
    }

    fn proof_for(
        &self,
        head: &Summary,
        t: &Timeline,
        current: Current,
    ) -> Result<(Build, PathBuf, String)> {
        let masters = self.root.join("masters");
        ensure!(
            current.revision == t.revision,
            "REV_CONFLICT: build the current revision first"
        );
        ensure!(
            current.generation.len() == 64
                && current.generation.bytes().all(|b| b.is_ascii_hexdigit()),
            "bad generation"
        );
        let dir = masters.join(&current.generation);
        let path = dir.join("proof.json");
        let proof = if self.meter_budget.is_some() {
            self.read_local(&path, 64 << 20)?
        } else {
            fs::read(path)?
        };
        ensure!(ba_data_abi::frames::sha256(&proof) == current.proof, "damaged proof");
        let b: Build = serde_json::from_slice(&proof)?;
        ensure!(
            b.revision == t.revision
                && b.generation == current.generation
                && b.root == head.root
                && b.timeline == head.catalog.active
                && b.movies
                    .iter()
                    .map(|m| m.profile)
                    .eq(t.profiles.iter().copied()),
            "stale or incomplete generation"
        );
        ensure!(
            b.movies
                .iter()
                .all(|m| m.file == format!("{}.mp4", m.profile.name())),
            "invalid movie filename"
        );
        Ok((b, dir, current.proof))
    }

    fn check_dependencies(
        &self,
        t: &Timeline,
        b: &Build,
        deps: &Dependencies,
        versions: &Versions,
    ) -> Result<()> {
        sound::check_inputs(self, t, usize::try_from(t.samples()?)?, versions)?;
        let objects: Vec<_> = deps
            .0
            .iter()
            .map(|(k, v)| (k, v))
            .chain(
                b.movies
                    .iter()
                    .flat_map(|m| m.segments.iter().map(|s| (&s.recipe, &s.payload))),
            )
            .collect();
        parallel::map(objects.len(), parallel::workers(0), |i| {
            let (id, digest) = objects[i];
            let path = self.state.join("objects").join(id);
            versions.verify(&path, digest, || cache::check(&self.state, id, digest))
        })?;

        Ok(())
    }

    fn reuse(
        &self,
        prior: (Build, PathBuf, String),
        t: &Timeline,
        pictures: &str,
        sources: &BTreeMap<String, Report>,
        stage: &Path,
        versions: &Versions,
    ) -> Result<Reuse> {
        let (mut b, dir, proof) = prior;
        let id = verified_key(&proof, pictures)?;
        let deps =
            cache::cached::<Dependencies>(&self.state, &id, || bail!("unverified generation"))?
                .value;
        self.check_dependencies(t, &b, &deps, versions)?;
        // Once a warm generation already describes this exact no-op,
        // avoid another full movie copy and fsync. Check the publication
        // pointer under the same revision lock used for a new generation.
        if !b.aac_encoded
            && b.remixed.is_empty()
            && &b.sources == sources
            && b.movies.iter().all(|m| {
                m.segments.iter().all(|s| !s.encoded)
                    && versions.unchanged(&dir.join(&m.file), &m.blake3)
            })
        {
            self.promote(t, || {
                let current: Current = project::load(&self.root.join("masters/current.json"))?;
                ensure!(
                    current.generation == b.generation
                        && current.proof == proof
                        && current.revision == t.revision,
                    "superseded build"
                );
                Ok(())
            })?;
            return Ok(Reuse::Current(b));
        }
        for m in &mut b.movies {
            let path = stage.join(&m.file);
            // Use a private copy (a CoW clone on APFS), never a hard link.
            // Require a stable source version across the copy, or validate
            // the actual staged bytes against both digests.
            let known = versions.copy(&dir.join(&m.file), &path, &m.blake3)?;
            let file = fs::File::options().write(true).open(&path)?;
            file.sync_all()?;
            ensure!(
                file.metadata()?.len() == m.bytes,
                "short master: {}",
                m.file
            );
            if !known {
                let (b3, sha, bytes) = blob::digest(&path)?;
                ensure!(
                    bytes == m.bytes && b3 == m.blake3 && sha == m.sha256,
                    "changed master: {}",
                    m.file
                );
            }
            for s in &mut m.segments {
                s.encoded = false;
            }
        }
        b.aac_encoded = false;
        b.remixed.clear();
        Ok(Reuse::Staged(b, deps))
    }

    pub(crate) fn meter_master(&self, t: &Timeline) -> Result<Vec<f32>> {
        let head = self.summary()?;
        ensure!(
            head.revision == t.revision,
            "REV_CONFLICT: current {}",
            head.revision
        );
        // A published mix may include an AAC compensation pass. An unbuilt
        // cut still has a well-defined first-pass pre-encode master.
        let mut calibration = master::Calibration::default();
        let pointer = self.root.join("masters/current.json");
        if pointer.try_exists()? {
            let current: Current = serde_json::from_slice(&self.read_local(&pointer, 4096)?)?;
            if current.revision == t.revision {
                calibration = self.proof_for(&head, t, current)?.0.sound.calibration;
            }
        }
        sound::master_pcm(self, t, calibration)
    }

    fn published(&self, rev: Option<u64>) -> Result<(Timeline, Build, PathBuf)> {
        let head = self.summary()?;
        let t = self.resolve(&head.catalog, &head.catalog.active, head.revision)?;
        ensure!(
            rev.is_none_or(|r| r == t.revision),
            "REV_CONFLICT: build the current revision first"
        );
        let (b, dir, _) = self.read_proof(&head, &t)?;
        for m in &b.movies {
            ensure!(
                file_hash(&dir.join(&m.file))? == m.sha256,
                "changed master: {}",
                m.file
            );
        }
        Ok((t, b, dir))
    }

    pub fn audio_source(&self, rev: Option<u64>) -> Result<AudioSource> {
        let (t, b, _) = self.published(rev)?;
        Ok(AudioSource {
            revision: t.revision,
            samples: b.sound.samples,
            root: self.state.clone(),
            proof: b.sound,
        })
    }

    pub fn verify(&self, rev: Option<u64>) -> Result<Build> {
        let report = self.source_report()?;
        ensure!(
            report["source_warnings"] == serde_json::json!([]),
            "stale dependencies: {report}"
        );
        let (t, mut b, dir) = self.published(rev)?;
        ensure!(
            overlay::Stack::resolve(self, &t)?.fingerprint()? == b.overlay_hash,
            "overlay media changed; rebuild the master"
        );
        let samples = usize::try_from(t.samples()?)?;
        let decode =
            |m: &Movie| decode_movie(&t, &dir.join(&m.file), m.profile, &m.segments, samples);
        let (sound, first) = std::thread::scope(|scope| -> Result<_> {
            let mix = scope.spawn(|| sound::render(self, &t, b.sound.calibration));
            let first = decode(&b.movies[0])?;
            Ok((mix.join().unwrap()?, first))
        })?;
        let mut first = Some(first);
        ensure!(
            sound.proof.blocks == b.sound.blocks && sound.proof.aac == b.sound.aac,
            "mix drift"
        );
        b.sound = sound.proof;
        for m in &mut b.movies {
            let decoded = match first.take() {
                Some(first) => first,
                None => decode(m)?,
            };
            m.qa = aligned(decoded, &sound.pcm)?;
            let mut calibration = b.sound.calibration;
            ensure!(
                !calibration.adjust(&m.qa.decoded_sound, &t.mastering)?,
                "decoded AAC misses mastering targets"
            );
        }
        b.beats = beats(&t)?;
        Ok(b)
    }

    pub fn sheet(&self, rev: Option<u64>) -> Result<Sheet> {
        let (t, b, dir) = self.published(rev)?;
        let beat_frames: Vec<u32> = b
            .beats
            .iter()
            .filter_map(|b| u32::try_from(b.frame).ok())
            .filter(|&f| f < t.end())
            .collect();
        let mut wanted: BTreeSet<_> = evidence::sampled(t.end()).into_iter().collect();
        for &cut in &b.cuts {
            wanted.extend(evidence::seam(cut, t.end()));
        }
        for &beat in &beat_frames {
            wanted.extend(evidence::beat_frames(beat, t.end()));
        }
        let frames = thumbnails(&t, &b.movies[0], &dir, |i| wanted.contains(&i))?;
        let directory = self.state.join("review").join(&b.generation).join("sheets");
        let sheets = evidence::sheets(&directory, t.end(), &b.cuts, &beat_frames, |i| {
            frames.get(&i).cloned().context("missing thumbnail")
        })?;
        json(&directory.join("sheets.json"), &sheets)?;
        Ok(Sheet {
            revision: t.revision,
            generation: b.generation,
            directory,
            sheets,
        })
    }

    pub fn media_index(&self, rev: Option<u64>, step: u32) -> Result<MediaIndex> {
        ensure!(step > 0, "thumbnail stride must be positive");
        let (t, b, dir) = self.published(rev)?;
        let m = b
            .movies
            .iter()
            .find(|m| m.profile == Profile::Phone)
            .unwrap_or(&b.movies[0]);
        let directory = self
            .state
            .join("review")
            .join(&b.generation)
            .join(format!("index-{step}"));
        let mut atlas = evidence::Atlas::new(&directory, step);
        let v = m.profile.video(&t);
        codec::decode_selected(
            &dir.join(&m.file),
            v,
            t.end(),
            t.samples()? as usize,
            |i| i.is_multiple_of(step),
            |i, planes| {
                atlas.push(i, color::to_rgb(v.size, planes, v.hdr)?)?;
                Ok(())
            },
        )?;
        let thumbnail_pages = atlas.finish()?;
        let peak_levels = evidence::peaks(&sound::render(self, &t, b.sound.calibration)?.pcm)?;
        let result = MediaIndex {
            revision: t.revision,
            generation: b.generation,
            media_id: m.blake3.clone(),
            movie: dir.join(&m.file).strip_prefix(&self.root)?.to_owned(),
            timing: m.qa.timing.clone(),
            thumbnail_pages,
            peak_levels,
            directory: directory.strip_prefix(&self.root)?.to_owned(),
        };
        json(&directory.join("index.json"), &result)?;
        Ok(result)
    }
}

fn thumbnails(
    t: &Timeline,
    m: &Movie,
    dir: &Path,
    want: impl Fn(u32) -> bool,
) -> Result<BTreeMap<u32, image::RgbImage>> {
    let v = m.profile.video(t);
    let mut out = BTreeMap::new();
    codec::decode_selected(
        &dir.join(&m.file),
        v,
        t.end(),
        t.samples()? as usize,
        want,
        |i, planes| {
            out.insert(i, thumbnail(color::to_rgb(v.size, planes, v.hdr)?));
            Ok(())
        },
    )?;
    Ok(out)
}

pub(crate) fn thumbnail(img: image::RgbImage) -> image::RgbImage {
    let (w, h) = img.dimensions();
    if w <= 320 && h <= 180 {
        return img;
    }
    let scale = (320.0 / f64::from(w)).min(180.0 / f64::from(h));
    image::imageops::thumbnail(
        &img,
        (f64::from(w) * scale).round().max(1.) as u32,
        (f64::from(h) * scale).round().max(1.) as u32,
    )
}
