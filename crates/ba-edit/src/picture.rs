//! Backward compile the two sides of joins and retimes. Resolve *only* the
//! consumed set of source times, once per take. Segment identity never includes
//! the record offset, review metadata, file hint or current edit revision.
use crate::{
    Blob, Project, cache,
    codec::{self, Packets, Video},
    compositor::{Blend, Pixels, Plan, Prepared},
    model::*,
    paint,
};
use anyhow::{Context, Result, ensure};
use ba_frames::{Frozen, Receipt, Report, key, sha256};
use image::{Rgb, RgbImage, imageops};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::Read,
    path::Path,
    sync::{Arc, Mutex},
};

pub type Renderer<'a> = dyn FnMut(&Frozen, &[i32], &Path) -> Result<()> + 'a;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Segment {
    pub at: Range,
    pub recipe: String,
    pub payload: String,
    pub encoded: bool,
}

// Only held rasters enter the two-entry cache. Keep residency independent
// of film length, and release the old shot as playback moves on.
#[derive(Default)]
struct Holds(Mutex<std::collections::VecDeque<(String, Pixels)>>);

pub(crate) struct Cut<'a> {
    project: &'a Project,
    // Plate paths must stay readable after lookup, through the last GOP.
    _store_read: Option<fs::File>,
    timeline: &'a Timeline,
    linear: bool,
    overlays: crate::overlay::Stack<'a>,
    rasters: BTreeMap<String, Vec<Blob>>,
    holds: Holds,
    spans: Vec<Span>,
    plates: BTreeMap<String, BTreeMap<i32, Receipt>>,
    images: BTreeMap<String, Blob>,
    pub sources: BTreeMap<String, Report>,
}

impl Profile {
    pub fn video(self, t: &Timeline) -> Video {
        let [w, h] = t.canvas;
        let size = if self == Self::Phone && w.min(h) > 720 {
            [w, h].map(|n| (n * 720 / w.min(h)) & !1)
        } else {
            [w, h]
        };
        Video {
            size,
            rate: t.rate,
            hdr: self == Self::Hdr10,
            crf: match self {
                Self::Sdr => 16,
                Self::Hdr10 => 18,
                Self::Phone => 22,
                Self::Web => 25,
            },
        }
    }
}

impl<'a> Cut<'a> {
    pub(crate) fn resolve(
        project: &'a Project,
        t: &'a Timeline,
        render: &mut Renderer<'_>,
        handles: bool,
        versions: &ba_frames::Versions,
    ) -> Result<Self> {
        let spans = t.spans()?;
        let mut linear = t.grade.linear()
            || t.clips
                .iter()
                .any(|c| c.transition.is_some_and(|t| matches!(t.kind, Effect::Over)));
        let overlays = crate::overlay::Stack::resolve(project, t)?;
        let mut rasters = BTreeMap::new();
        let mut images = BTreeMap::new();
        let mut needed: BTreeMap<&str, BTreeSet<i32>> = BTreeMap::new();
        for s in &spans {
            for i in s.clip - usize::from(s.join)..=s.clip {
                let c = &t.clips[i];
                let take = t.selected(&c.shot)?;
                if matches!(take.source, Source::RasterReel { .. }) {
                    if !rasters.contains_key(&c.shot) {
                        let blobs = project.raster_blobs(take)?;
                        for blob in &blobs {
                            versions.verify(
                                &project.root.join(&blob.path),
                                &blob.blake3,
                                || project.check_blob(blob).map(drop),
                            )?;
                        }
                        rasters.insert(c.shot.clone(), blobs);
                    }
                    continue;
                }
                if let Source::Image { asset_hash, .. } = &t.selected(&c.shot)?.source
                    && !images.contains_key(asset_hash)
                {
                    let blob = project.asset_blob(asset_hash)?;
                    linear |= verify_image(project, &blob)?;
                    images.insert(asset_hash.clone(), blob);
                }
                if matches!(
                    t.selected(&c.shot)?.source,
                    Source::Solid { .. } | Source::Card { .. } | Source::Image { .. }
                ) {
                    continue;
                }
                let times = needed.entry(&c.shot).or_default();
                for f in s.at[0]..s.at[1] {
                    times.insert(c.source_at(f)?);
                }
            }
        }
        let mut plates = BTreeMap::new();
        let store_read = (!needed.is_empty())
            .then(|| project.store.pin())
            .transpose()?;
        let mut sources = BTreeMap::new();
        for (name, times) in needed {
            let take = t.selected(name)?;
            let times: Vec<_> = if handles {
                (take.available[0]..take.available[1]).collect()
            } else {
                times.into_iter().collect()
            };
            let reel = match &take.source {
                Source::Reel { index } => {
                    let reel: crate::reel::Reel = project.get_page("reels", index)?;
                    reel.validate(take.available, t.canvas)?;
                    Some(reel)
                }
                Source::Scene { .. } => None,
                _ => anyhow::bail!("unsealed source {name}"),
            };
            let frozen = match (&take.source, &reel) {
                (_, Some(r)) => &r.frozen,
                (Source::Scene { frozen }, _) => frozen,
                _ => unreachable!(),
            };
            let (ready, report) = if let Some(reel) = &reel {
                project.store.resolve_pinned_with(
                    frozen,
                    &times,
                    |f| {
                        let frame = &reel.frames[&f];
                        // A valid derivative must not conceal damage to a
                        // durable original, even when no pixels are needed.
                        if !handles {
                            let blob = &frame.blob;
                            versions.verify(
                                &project.root.join(&blob.path),
                                &blob.blake3,
                                || project.check_blob(blob).map(drop),
                            )?;
                        }
                        Ok(&frame.receipt)
                    },
                    |f| {
                        // The store also verifies the SHA-256 and pixels against the receipt.
                        picture_bytes(project, &reel.frames[&f].blob)
                    },
                    versions,
                )?
            } else {
                project
                    .store
                    .resolve(frozen, &times, 1, 48, None, |frames, stage| {
                        render(frozen, frames, stage)
                    })?
            };
            let mut map = BTreeMap::new();
            for r in ready.frames {
                if let Some(reel) = &reel {
                    ensure!(
                        r.pixels == reel.frames[&r.frame].receipt.pixels,
                        "pixel drift in {name} frame {}",
                        r.frame
                    );
                }
                map.insert(r.frame, r);
            }
            plates.insert(name.to_owned(), map);
            sources.insert(name.to_owned(), report);
        }
        Ok(Self {
            project,
            _store_read: store_read,
            timeline: t,
            linear,
            spans,
            plates,
            images,
            overlays,
            rasters,
            holds: Holds::default(),
            sources,
        })
    }

    fn cell(&self, i: usize, f: u32) -> Result<Cell<'_>> {
        let clip = &self.timeline.clips[i];
        let source = clip.source_at(f)?;
        self.source_cell(&clip.shot, source)
    }

    fn source_cell(&self, shot: &str, source: i32) -> Result<Cell<'_>> {
        let take = self.timeline.selected(shot)?;
        Ok(match &take.source {
            Source::RasterReel { .. } => {
                let frames = &self.rasters[shot];
                let i = if frames.len() == 1 {
                    0
                } else {
                    usize::try_from(
                        source
                            .checked_sub(take.available[0])
                            .context("invalid raster time")?,
                    )?
                };
                Cell::Raster(
                    frames.get(i).context("missing raster frame")?,
                    (frames.len() == 1).then_some(&self.holds),
                )
            }
            Source::Solid { rgb } => Cell::Solid(*rgb),
            Source::Image { asset_hash, .. } => Cell::Image(&self.images[asset_hash]),
            Source::Card {
                title,
                ink,
                background,
                blink,
            } => Cell::Card(
                title,
                *ink,
                *background,
                blink.map(|[a, b]| (a..b).contains(&source)),
            ),
            _ => Cell::Plate(&self.plates[shot][&source]),
        })
    }

    fn linear_base(&self, s: Span) -> bool {
        self.linear
            || (s.clip - usize::from(s.join)..=s.clip)
                .any(|i| self.rasters.contains_key(&self.timeline.clips[i].shot))
    }

    fn recipe(&self, s: Span, v: Video) -> Result<(String, Vec<String>)> {
        let mut ordered = Vec::new();
        for f in s.at[0]..s.at[1] {
            let mut hash = self.cell(s.clip, f)?.digest()?;
            if s.join {
                let t = self.timeline.clips[s.clip]
                    .transition
                    .context("missing join")?;
                hash = key(
                    "join:v1",
                    &(self.cell(s.clip - 1, f)?.digest()?, hash, t, f - s.at[0]),
                )?;
            }
            ordered.push(self.overlays.frame_key(f, hash)?);
        }
        let id = key(
            if self.linear_base(s) {
                "linear-gop:v2"
            } else {
                "closed-gop:v3"
            },
            &(
                codec::identity()?,
                self.timeline.canvas,
                self.timeline.grade,
                v,
                &ordered,
            ),
        )?;
        Ok((id, ordered))
    }

    pub(crate) fn spans(&self) -> &[Span] {
        &self.spans
    }

    fn plan(&self, dst: [u32; 2]) -> Result<Arc<Plan>> {
        Ok(Arc::new(Plan::new(
            self.timeline.canvas,
            dst,
            self.timeline.grade,
        )?))
    }

    fn prepare(&self, s: Span, frame: u32, plan: &Arc<Plan>) -> Result<Prepared> {
        let src = self.timeline.canvas;
        let current = self.cell(s.clip, frame)?.linear(self.project, src)?;
        let (a, b, blend) = if s.join {
            let t = self.timeline.clips[s.clip]
                .transition
                .context("missing join")?;
            let i = frame - s.at[0];
            let n = t.left + t.right - 1;
            let weight = i as f32 / n as f32;
            let blend = match t.kind {
                Effect::Dissolve => Blend::Dissolve(weight),
                Effect::Dip => Blend::Dip(weight),
                Effect::Wipe => {
                    Blend::Wipe((u64::from(i) * u64::from(src[0]) / u64::from(n)) as u32)
                }
                Effect::Over => Blend::Over,
            };
            (
                self.cell(s.clip - 1, frame)?.linear(self.project, src)?,
                current,
                blend,
            )
        } else {
            (current, Pixels::default(), Blend::Single)
        };
        Prepared::with_layers(
            plan.clone(),
            a,
            b,
            blend,
            self.project.gpu,
            self.overlays.layers(self.project, frame)?,
        )
    }

    pub(crate) fn source_image(&self, shot: &str, source: i32) -> Result<RgbImage> {
        if self.linear || self.rasters.contains_key(shot) {
            let src = self.timeline.canvas;
            let a = self.source_cell(shot, source)?.linear(self.project, src)?;
            return Prepared::new(
                self.plan(src)?,
                a,
                Pixels::default(),
                Blend::Single,
                self.project.gpu,
            )
            .finish();
        }
        let mut image = self
            .source_cell(shot, source)?
            .draw(self.project, self.timeline.canvas)?;
        paint::grade(&mut image, self.timeline.grade);
        Ok(image)
    }

    pub(crate) fn image(&self, s: Span, frame: u32, v: Video) -> Result<RgbImage> {
        if self.linear_base(s) {
            return self.prepare(s, frame, &self.plan(v.size)?)?.finish();
        }
        let draw = |idx| {
            self.cell(idx, frame)?
                .draw(self.project, self.timeline.canvas)
        };
        let mut img = draw(s.clip)?;
        if s.join {
            let tr = self.timeline.clips[s.clip]
                .transition
                .context("missing join")?;
            img = paint::transition(
                draw(s.clip - 1)?,
                img,
                tr.kind,
                frame - s.at[0],
                tr.left + tr.right,
            )?;
        }
        paint::grade(&mut img, self.timeline.grade);
        if v.size != self.timeline.canvas {
            img = imageops::resize(&img, v.size[0], v.size[1], imageops::FilterType::Triangle);
        }
        // Preserve the legacy transition, exposure and resize tables even
        // under transparent pixels. Composite only the affected frames.
        if self.overlays.overlaps([frame, frame + 1]) {
            let layers = self.overlays.layers(self.project, frame)?;
            let mut plan = Plan::new(v.size, v.size, Grade::default())?;
            plan.canvas = self.timeline.canvas;
            return Prepared::with_layers(
                Arc::new(plan),
                Arc::new(linear_pixels(image::DynamicImage::ImageRgb8(img))?),
                Pixels::default(),
                Blend::Single,
                self.project.gpu,
                layers,
            )?
            .finish();
        }
        Ok(img)
    }

    pub fn overlay_hash(&self) -> Result<Option<String>> {
        self.overlays.fingerprint()
    }

    // The catalog pins reel pages, but a host can regenerate a scene
    // under the same frozen dependency key. Bind the actual resolved pixels.
    pub fn fingerprint(&self) -> Result<String> {
        if let Some(hash) = self.overlay_hash()? {
            return key("resolved-overlays:v1", &(&self.plates, hash));
        }
        key("resolved-plates:v1", &self.plates)
    }

    fn linear_segment(
        &self,
        s: Span,
        video: Video,
        pixels: &[String],
        plan: &Arc<Plan>,
    ) -> Result<Packets> {
        // A rendezvous bounds live source pairs at two. Once the consumer
        // owns a job the producer can decode and dispatch the next while
        // readback, conversion to planes and codec submission run in order.
        std::thread::scope(|scope| {
            let (tx, rx) = std::sync::mpsc::sync_channel(0);
            let producer = std::thread::Builder::new().spawn_scoped(scope, move || {
                for i in 0..pixels.len() {
                    let hold = i > 0 && pixels[i] == pixels[i - 1];
                    let job = (!hold)
                        .then(|| self.prepare(s, s.at[0] + i as u32, plan))
                        .transpose();
                    if tx.send(job).is_err() {
                        break;
                    }
                }
            })?;
            let result = codec::picture_planes(video, pixels.len(), |_| {
                rx.recv()??
                    .map(|job| codec::planes(video, &job.finish()?))
                    .transpose()
            });
            drop(rx);
            producer.join().unwrap();
            result
        })
    }

    pub fn playlist(&self, v: Video) -> Result<(Vec<Packets>, Vec<Segment>)> {
        let [w, h] = v.size;
        // Each encoder has its own workers and reference surfaces.
        let plan = (self.linear || !self.rasters.is_empty())
            .then(|| self.plan(v.size))
            .transpose()?;
        let limit = if plan.is_some() || !self.timeline.overlays.is_empty() {
            // Bound live linear surfaces as well as encoder workers. Two
            // independent GOPs can overlap YUV packing and codec submission
            // with the shared two-slot GPU queue on wide hosts.
            let pixels = u64::from(self.timeline.canvas[0]) * u64::from(self.timeline.canvas[1]);
            if self.project.gpu
                && pixels <= 1920 * 1080
                && crate::parallel::workers(pixels) >= 12
                && !self.timeline.overlays.is_empty()
            {
                2
            } else {
                1
            }
        } else {
            (crate::parallel::workers(u64::from(w) * u64::from(h)) / 2).max(1)
        };
        let mut recipes = BTreeMap::new();
        let mut jobs = Vec::new();
        let mut indices = Vec::new();
        for &s in &self.spans {
            let (recipe, pixels) = self.recipe(s, v)?;
            let index = *recipes.entry(recipe.clone()).or_insert_with(|| {
                jobs.push((s, recipe, pixels));
                jobs.len() - 1
            });
            indices.push(index);
        }
        let mut results = crate::parallel::map(jobs.len(), limit, |i| {
            let (s, recipe, pixels) = &jobs[i];
            let count = (s.at[1] - s.at[0]) as usize;
            let video = cache::cached(&self.project.state, recipe, || {
                if let Some(plan) = &plan
                    && self.linear_base(*s)
                {
                    return self.linear_segment(*s, v, pixels, plan);
                }
                let draw = |i: usize| {
                    if i > 0 && pixels[i] == pixels[i - 1] {
                        return Ok(None);
                    }
                    let image = self.image(*s, s.at[0] + i as u32, v)?;
                    codec::planes(v, &image).map(Some)
                };
                if count < 3 || u64::from(w) * u64::from(h) < 256 * 256 || limit == 1 {
                    return codec::picture_planes(v, count, draw);
                }
                // The consumer alone owns the codec and its AVFrame. One
                // queued frame per GOP bounds memory and preserves holds.
                std::thread::scope(|scope| {
                    let (tx, rx) = std::sync::mpsc::sync_channel(1);
                    let producer = std::thread::Builder::new().spawn_scoped(scope, move || {
                        for i in 0..count {
                            if tx.send(draw(i)).is_err() {
                                break;
                            }
                        }
                    })?;
                    let result = codec::picture_planes(v, count, |_| rx.recv()?);
                    drop(rx); // also wake a blocked producer on codec failure
                    producer.join().unwrap();
                    result
                })
            })?;
            ensure!(video.value.units.len() == count, "segment length mismatch");
            Ok(Some(video))
        })?;
        let mut segments = Vec::new();
        let mut packets = Vec::new();
        for (&s, index) in self.spans.iter().zip(indices) {
            let recipe = jobs[index].1.clone();
            // Repeated GOPs are hits after their first occurrence, even on
            // a cold build. Never race two encoders for the same cache key.
            let video = match results[index].take() {
                Some(first) => first,
                None => cache::cached(&self.project.state, &recipe, || {
                    anyhow::bail!("lost repeated GOP")
                })?,
            };
            segments.push(Segment {
                at: s.at,
                recipe,
                payload: video.digest,
                encoded: !video.hit,
            });
            packets.push(video.value);
        }
        Ok((packets, segments))
    }
}

/// Sniff the same stream we verify, without buffering a whole image on a warm build.
fn verify_image(p: &Project, blob: &Blob) -> Result<bool> {
    use sha2::{Digest, Sha256};
    p.with_file(&p.root.join(&blob.path), blob.bytes, |input| {
        ensure!(input.limit() == blob.bytes, "blob size mismatch");
        let mut b3 = blake3::Hasher::new();
        let mut sha = Sha256::new();
        let mut buf = vec![0; 1 << 17];
        let mut exr = false;
        while input.limit() > 0 {
            let remaining = input.limit();
            let n = remaining.min(buf.len() as u64) as usize;
            input.read_exact(&mut buf[..n])?;
            if remaining == blob.bytes {
                exr = buf[..n].starts_with(&[0x76, 0x2f, 0x31, 0x01]);
            }
            b3.update(&buf[..n]);
            sha.update(&buf[..n]);
        }
        ensure!(
            b3.finalize().to_hex().as_str() == blob.blake3
                && format!("{:x}", sha.finalize()) == blob.sha256,
            "blob content mismatch"
        );
        Ok(exr)
    })
}

fn picture_bytes(p: &Project, blob: &Blob) -> Result<Vec<u8>> {
    let data = p.read_scoped(&blob.path, usize::try_from(blob.bytes)?)?;
    ensure!(
        data.len() as u64 == blob.bytes && blake3::hash(&data).to_hex().as_str() == blob.blake3,
        "changed pinned picture"
    );
    Ok(data)
}

fn plate_bytes(p: &Project, r: &Receipt) -> Result<Vec<u8>> {
    let path = p.store.blob(r)?;
    let data = if path.starts_with(&p.root) {
        p.read_local(&path, usize::try_from(r.bytes)?)?
    } else {
        // Only a host-configured frame store can live outside the project.
        fs::read(path)?
    };
    ensure!(
        data.len() as u64 == r.bytes && sha256(&data) == r.blob,
        "source frame changed during encode"
    );
    Ok(data)
}

enum Cell<'a> {
    Image(&'a Blob),
    Raster(&'a Blob, Option<&'a Holds>),
    Solid([u8; 3]),
    Card(&'a str, [u8; 3], [u8; 3], Option<bool>),
    Plate(&'a Receipt),
}

// Check a still's header against the cut before allocating its raster.
fn decode_still(data: &[u8], size: [u32; 2]) -> Result<image::DynamicImage> {
    let mut reader = image::ImageReader::new(std::io::Cursor::new(data)).with_guessed_format()?;
    if reader.format() == Some(image::ImageFormat::OpenExr) {
        let [w, h] = ba_imaging::exr_dimensions_from_bytes(data, None)
            .map_err(anyhow::Error::msg)?;
        ensure!(
            w <= size[0] && h <= size[1],
            "EXR raster {w}x{h} exceeds limit {}x{}",
            size[0],
            size[1]
        );
        let decoded = ba_imaging::read_exr_rgba_from_bytes(data, None)
            .map_err(anyhow::Error::msg)?;
        return decoded.into_dynamic_image().map_err(anyhow::Error::msg);
    }
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(size[0]);
    limits.max_image_height = Some(size[1]);
    limits.max_alloc = Some(u64::from(size[0]) * u64::from(size[1]) * 16 + (16 << 20));
    reader.limits(limits);
    Ok(reader.decode()?)
}

impl Cell<'_> {
    fn digest(&self) -> Result<String> {
        match self {
            Self::Image(blob) => key("image:v1", &blob.blake3),
            Self::Raster(blob, _) => key("raster:v1", &blob.blake3),
            Self::Solid(rgb) => key("solid:v1", rgb),
            Self::Card(text, ink, bg, closed) => key("font8x8:v1", &(text, ink, bg, closed)),
            Self::Plate(r) => Ok(r.pixels.clone()),
        }
    }

    fn linear(self, p: &Project, size: [u32; 2]) -> Result<Pixels> {
        use image::DynamicImage;
        let image = match self {
            Self::Raster(blob, cache) => {
                let mut cache = cache
                    .filter(|_| u64::from(size[0]) * u64::from(size[1]) <= 8 << 20)
                    .map(|holds| {
                        holds
                            .0
                            .lock()
                            .map_err(|_| anyhow::anyhow!("raster cache unavailable"))
                    })
                    .transpose()?;
                if let Some((_, pixels)) = cache
                    .as_ref()
                    .and_then(|q| q.iter().find(|(hash, _)| hash == &blob.blake3))
                {
                    return Ok(pixels.clone());
                }
                let data = picture_bytes(p, blob)?;
                let pixels = Arc::new(decode_raster(&data, size)?);
                if let Some(q) = &mut cache {
                    q.truncate(1);
                    q.push_front((blob.blake3.clone(), pixels.clone()));
                }
                return Ok(pixels);
            }
            Self::Image(blob) => {
                let data = picture_bytes(p, blob)?;
                decode_still(&data, size)?
            }
            Self::Plate(r) => {
                let data = plate_bytes(p, r)?;
                image::load_from_memory_with_format(&data, image::ImageFormat::Png)?
            }
            other => DynamicImage::ImageRgb8(other.draw(p, size)?),
        };
        ensure!(
            [image.width(), image.height()] == size,
            "source raster differs from sequence"
        );
        linear_pixels(image).map(Arc::new)
    }

    fn draw(self, p: &Project, size: [u32; 2]) -> Result<RgbImage> {
        match self {
            Self::Raster(..) => anyhow::bail!("raster needs linear compositor"),
            Self::Image(blob) => {
                let data = picture_bytes(p, blob)?;
                let image = decode_still(&data, size)?;
                ensure!(
                    [image.width(), image.height()] == size,
                    "bin image raster differs from sequence"
                );
                Ok(paint::flatten(image.into_rgba8()))
            }
            Self::Solid(rgb) => Ok(RgbImage::from_pixel(size[0], size[1], Rgb(rgb))),
            Self::Card(text, ink, bg, closed) => paint::card(size, text, ink, bg, closed),
            Self::Plate(r) => {
                let data = plate_bytes(p, r)?;
                // The frame store already checked the complete zlib stream
                // at import/restore. Keep png's SIMD row filters for drawing.
                let decoded = image::load_from_memory_with_format(&data, image::ImageFormat::Png)?;
                if !r.alpha {
                    return Ok(decoded.into_rgb8());
                }
                Ok(paint::flatten(decoded.into_rgba8()))
            }
        }
    }
}

pub(crate) fn raster_size(data: &[u8]) -> Result<[u32; 2]> {
    let reader = image::ImageReader::new(std::io::Cursor::new(data)).with_guessed_format()?;
    use image::ImageFormat::{Jpeg, OpenExr, Png, WebP};
    let format = reader.format();
    ensure!(
        matches!(format, Some(Png | Jpeg | WebP | OpenExr)),
        "expected PNG, JPEG, WebP or EXR"
    );
    let (w, h) = if format == Some(OpenExr) {
        let [w, h] = ba_imaging::exr_dimensions_from_bytes(data, None)
            .map_err(anyhow::Error::msg)?;
        (w, h)
    } else {
        reader.into_dimensions()?
    };
    ensure!(
        (1..=16384).contains(&w)
            && (1..=16384).contains(&h)
            && u64::from(w) * u64::from(h) <= 16 << 20,
        "raster exceeds pixel limit"
    );
    Ok([w, h])
}

pub(crate) fn decode_raster(data: &[u8], dst: [u32; 2]) -> Result<Vec<[f32; 4]>> {
    let size = raster_size(data)?;
    let image = decode_still(data, size)?;
    ensure!(
        [image.width(), image.height()] == size,
        "raster dimensions changed"
    );
    let mut pixels = linear_pixels(image)?;
    // Coverage zero means no contribution, even for emissive EXR samples.
    for pixel in &mut pixels {
        if pixel[3] == 0. {
            *pixel = [0.; 4];
        }
    }
    if size == dst {
        return Ok(pixels);
    }
    // Sample associated floats directly. imageops::resize clamps HDR values
    // to 1 and allocates a src_width × dst_height intermediate for wide strips.
    ensure!(
        u64::from(dst[0]) * u64::from(dst[1]) <= 16 << 20,
        "raster resize exceeds pixel limit"
    );
    let source = image::Rgba32FImage::from_raw(size[0], size[1], pixels.into_flattened())
        .context("invalid raster")?;
    let mut out = Vec::with_capacity(dst[0] as usize * dst[1] as usize);
    for y in 0..dst[1] {
        let v = (y as f32 + 0.5) / dst[1] as f32;
        for x in 0..dst[0] {
            let u = (x as f32 + 0.5) / dst[0] as f32;
            out.push(
                imageops::sample_bilinear(&source, u, v)
                    .context("invalid raster sample")?
                    .0,
            );
        }
    }
    Ok(out)
}

fn linear_pixels(image: image::DynamicImage) -> Result<Vec<[f32; 4]>> {
    use image::DynamicImage;
    let exr = matches!(
        image,
        DynamicImage::ImageRgb32F(_) | DynamicImage::ImageRgba32F(_)
    );
    if !exr && image.color().bits_per_pixel() <= u16::from(image.color().channel_count()) * 8 {
        let dec = &paint::tables().0;
        return Ok(image
            .into_rgba8()
            .pixels()
            .map(|p| {
                let [r, g, b, a] = p.0;
                let a = f32::from(a) / 255.;
                [
                    dec[r as usize] * a,
                    dec[g as usize] * a,
                    dec[b as usize] * a,
                    a,
                ]
            })
            .collect());
    }
    let mut data = image.into_rgba32f().into_raw();
    for pixel in data.as_chunks_mut::<4>().0 {
        if exr {
            // OpenEXR stores associated RGB (including possible emission at alpha zero).
            ensure!(
                pixel.iter().all(|v| v.is_finite()) && (0.0..=1.).contains(&pixel[3]),
                "invalid EXR pixel"
            );
        } else {
            let a = pixel[3];
            for v in &mut pixel[..3] {
                *v = a * if *v <= 0.04045 {
                    *v / 12.92
                } else {
                    ((*v + 0.055) / 1.055).powf(2.4)
                };
            }
        }
    }
    Ok(bytemuck::allocation::cast_slice_box(data.into_boxed_slice()).into_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_coordinates_survive_profile_resize_across_cut() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let p = Project::open(dir.path())?.with_gpu(false);
        RgbImage::new(12, 12).save(dir.path().join("base.png"))?;
        RgbImage::from_pixel(5, 5, Rgb([255; 3])).save(dir.path().join("mark.png"))?;
        p.init(serde_json::from_value(serde_json::json!({
            "schema":"baku.edit/1","canvas":[12,12],"rate":[24,1],
            "shots":{
                "legacy":{"pick":"a","takes":{"a":{"available":[0,1],"source":{"kind":"solid","rgb":[0,0,0]}}}},
                "linear":{"pick":"a","takes":{"a":{"available":[0,1],"source":{"kind":"raster","path":"base.png"}}}}
            },
            "clips":[{"id":"a","shot":"legacy","at":[0,1]},{"id":"b","shot":"linear","at":[1,2]}],
            "overlays":[{"id":"mark","at":[0,2],"path":"mark.png","x":1,"y":2}]
        }))?)?;
        let t = p.snapshot()?;
        let cut = Cut::resolve(
            &p,
            &t,
            &mut |_, _, _| unreachable!(),
            false,
            &Default::default(),
        )?;
        let mut video = Profile::Phone.video(&t);
        video.size = [8, 6];
        let a = cut.image(cut.spans[0], 0, video)?;
        assert_eq!(a, cut.image(cut.spans[1], 1, video)?);
        assert!((1..255).contains(&a.get_pixel(0, 1)[0]));
        Ok(())
    }

    #[test]
    fn resized_hdr_preserves_highlights_and_zero_coverage() -> Result<()> {
        let mut exr = image::Rgba32FImage::new(2, 1);
        exr.put_pixel(0, 0, image::Rgba([4., 0., 0., 0.5]));
        exr.put_pixel(1, 0, image::Rgba([0., 2., 0., 0.]));
        let mut bytes = std::io::Cursor::new(Vec::new());
        exr.write_to(&mut bytes, image::ImageFormat::OpenExr)?;
        let pixels = decode_raster(bytes.get_ref(), [3, 1])?;
        assert_eq!(pixels, [[4., 0., 0., 0.5], [2., 0., 0., 0.25], [0.; 4]]);
        assert!(decode_raster(bytes.get_ref(), [16384, 16384]).is_err());
        Ok(())
    }

    #[test]
    fn beauty_and_multilayer_exr_match_flat_exr_raster_decoding() -> Result<()> {
        use exr::prelude::{
            AnyChannel, AnyChannels, Compression, Encoding, FlatSamples, Image, Layer,
            LayerAttributes, SmallVec, WritableImage,
        };
        let encode = |channels: &[(&str, Vec<f32>)]| -> Vec<u8> {
            let mut list: SmallVec<[AnyChannel<FlatSamples>; 4]> = SmallVec::new();
            for (name, vals) in channels {
                list.push(AnyChannel::new(*name, FlatSamples::F32(vals.clone())));
            }
            let encoding = Encoding {
                compression: Compression::ZIP16,
                ..Encoding::FAST_LOSSLESS
            };
            let layer = Layer::new(
                (2, 1),
                LayerAttributes::default(),
                encoding,
                AnyChannels::sort(list),
            );
            let mut buf = std::io::Cursor::new(Vec::new());
            Image::from_layer(layer).write().to_buffered(&mut buf).unwrap();
            buf.into_inner()
        };

        let flat = encode(&[
            ("R", vec![4., 0.]),
            ("G", vec![0., 2.]),
            ("B", vec![0., 0.]),
            ("A", vec![0.5, 0.]),
        ]);
        let beauty = encode(&[
            ("beauty.R", vec![4., 0.]),
            ("beauty.G", vec![0., 2.]),
            ("beauty.B", vec![0., 0.]),
            ("beauty.A", vec![0.5, 0.]),
            ("normal.R", vec![0., 1.]),
            ("normal.G", vec![0., 0.]),
            ("normal.B", vec![1., 0.]),
            ("depth", vec![3., 5.]),
        ]);
        assert_eq!(raster_size(&beauty)?, [2, 1]);
        assert_eq!(decode_raster(&beauty, [3, 1])?, decode_raster(&flat, [3, 1])?);
        assert!(decode_still(&beauty, [1, 1]).is_err());

        // Depth-only EXR returns a clear error listing available channels.
        let depth_only = encode(&[("depth", vec![3., 5.])]);
        let err = raster_size(&depth_only).unwrap_err().to_string();
        assert!(err.contains("depth"), "err={err}");

        // Sequence loader AgX parity between flat and beauty EXR.
        let dir = tempfile::tempdir()?;
        let flat_path = dir.path().join("flat.exr");
        let beauty_path = dir.path().join("beauty.exr");
        std::fs::write(&flat_path, &flat)?;
        std::fs::write(&beauty_path, &beauty)?;
        let flat_rgb = crate::codec::sequence::load_frame_rgb8(&flat_path)?;
        let beauty_rgb = crate::codec::sequence::load_frame_rgb8(&beauty_path)?;
        assert_eq!(beauty_rgb, flat_rgb);
        assert!(beauty_rgb.get_pixel(0, 0)[0] > 100);
        Ok(())
    }
}
