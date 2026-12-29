//! BAFLUID1 is a sealed blend prefix, shared track indexes, deduplicated
//! sample extents and a JSON footer. Project it *before* offering a lease.
//! No paths are resolved, and no per-worker copy of the large files is made.
use crate::{
    Hash, Unit,
    broker::Bundle,
    manifest::{CHUNK_SIZE, Chunk, Manifest},
};
use anyhow::{Context, Result, ensure};
use ba_protocol::farm::{linked, sim_bundle};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
    sync::Arc,
};

const MAGIC: &[u8; 8] = b"BAFLUID1";
const MAX_INDEX: usize = 32 << 20;
type Span = Range<usize>;

#[derive(Clone, Serialize, Deserialize)]
struct Sample {
    number: u32,
    data: Option<Span>,
    scalars: Option<Span>,
}

#[derive(Serialize, Deserialize)]
struct Track {
    name: String,
    layer: String,
    index: Option<Span>,
    frames: BTreeMap<i32, Sample>,
}

struct SimSlice {
    index: sim_bundle::SimIndex,
    /// Indices into `index.snow_chunks` referenced by every frame of at least
    /// one multi-frame snow track (static hillside chunks). Placed in the
    /// shared prefix so workers swarm-share them and fetch them once.
    shared_chunks: BTreeSet<u32>,
}

#[derive(Serialize, Deserialize)]
pub(crate) struct Index {
    blend: usize,
    tracks: Vec<Track>,
    #[serde(skip)]
    sim: Option<SimSlice>,
    #[serde(skip)]
    cold_bytes: u64,
    #[serde(skip)]
    sample_peak: u64,
}

impl Index {
    pub fn parse(bytes: &[u8]) -> Result<Option<Arc<Self>>> {
        let linked = linked::Index::parse(bytes).map_err(anyhow::Error::msg)?;
        let scene = &bytes[..linked.as_ref().map_or(bytes.len(), |i| i.scene_len)];
        if scene.ends_with(sim_bundle::MAGIC) {
            return Self::parse_sim(bytes, scene, linked.as_ref()).map(Some);
        }
        let Some(body) = scene.strip_suffix(MAGIC) else {
            return Ok(None);
        };
        let end = body.len().checked_sub(4).context("short fluid footer")?;
        let len = u32::from_le_bytes(body[end..].try_into()?) as usize;
        ensure!(len <= MAX_INDEX && len <= end, "invalid fluid index");
        let mut index: Self = serde_json::from_slice(&body[end - len..end])?;
        ensure!(
            index.blend > 0 && index.blend <= end - len && !index.tracks.is_empty(),
            "invalid blend prefix"
        );
        // A projection cuts a leaf at every independent source extent.
        // Bound the worst possible physical slice before creating a Run;
        // repeated samples and full-size leaves can only reduce this count.
        let linked_tails = linked.as_ref().map_or(0, |i| i.files.len() + 1);
        let mut tails = 2 + linked_tails; // blend and fluid footer
        let mut spans = BTreeMap::new();
        for track in &index.tracks {
            tails += usize::from(track.index.is_some());
            for scalar in [false, true] {
                tails += track
                    .frames
                    .values()
                    .filter(|s| {
                        if scalar {
                            s.scalars.is_some()
                        } else {
                            s.data.is_some()
                        }
                    })
                    .take(crate::wire::MAX_UNITS)
                    .count();
            }
            ensure!(
                tails <= crate::manifest::MAX_TAILS,
                "fluid projection exceeds descriptor capacity"
            );
            for span in track.index.iter().chain(
                track
                    .frames
                    .values()
                    .flat_map(|s| s.data.iter().chain(&s.scalars)),
            ) {
                ensure!(
                    span.start >= index.blend && span.start < span.end && span.end <= end - len,
                    "invalid fluid extent"
                );
                ensure!(
                    spans
                        .insert(span.start, span.end)
                        .is_none_or(|old| old == span.end),
                    "aliased fluid extent"
                );
            }
        }
        let mut next = index.blend;
        for (start, end) in spans {
            ensure!(start == next, "overlap or gap in fluid extents");
            next = end;
        }
        ensure!(next == end - len, "unindexed fluid payload");
        // A cold lane always gets one exposure first. Estimate that
        // payload rather than pricing a 90-frame cache into every offer.
        let mut fixed = bytes.len() - (end - len - index.blend);
        let mut peaks = BTreeMap::<i32, u64>::new();
        for track in &index.tracks {
            fixed = fixed.saturating_add(track.index.as_ref().map_or(0, Span::len));
            for (&frame, sample) in &track.frames {
                let size = peaks.entry(frame).or_default();
                for span in sample.data.iter().chain(&sample.scalars) {
                    *size = size.saturating_add(span.len() as u64);
                }
            }
        }
        index.sample_peak = peaks.into_values().max().unwrap_or(0);
        index.cold_bytes = (fixed as u64)
            .saturating_add(index.sample_peak)
            .min(bytes.len() as u64);
        Ok(Some(Arc::new(index)))
    }

    /// Sorted list of frames present across every track in this index
    /// (every frame for which `project_delta` is guaranteed to succeed).
    pub fn available_frames(&self) -> Vec<i32> {
        let mut common: Option<BTreeSet<i32>> = None;
        let mut intersect = |frames: BTreeSet<i32>| {
            common = Some(match common.take() {
                None => frames,
                Some(prev) => prev.intersection(&frames).copied().collect(),
            });
        };
        if let Some(slice) = &self.sim {
            let sim = &slice.index;
            for t in &sim.fluid_tracks {
                intersect(t.frames.keys().copied().collect());
            }
            for t in &sim.snow_tracks {
                intersect(t.frames.keys().copied().collect());
            }
            for t in &sim.liquid01_tracks {
                intersect(t.frames.keys().copied().collect());
            }
            for t in &sim.actor_tracks {
                intersect(t.frames.keys().copied().collect());
            }
        } else {
            for t in &self.tracks {
                intersect(t.frames.keys().copied().collect());
            }
        }
        common.map(|s| s.into_iter().collect()).unwrap_or_default()
    }

    pub fn estimate(&self, warm: bool, units: usize, total: u64) -> u64 {
        let shared = if warm {
            0
        } else {
            self.cold_bytes.saturating_sub(self.sample_peak)
        };
        shared
            .saturating_add(self.sample_peak.saturating_mul(units as u64))
            .min(total)
    }

    fn parse_sim(
        bytes: &[u8],
        scene: &[u8],
        linked: Option<&linked::Index>,
    ) -> Result<Arc<Self>> {
        let (sim, payload_end) = sim_bundle::SimIndex::parse_from_scene(scene)
            .map_err(anyhow::Error::msg)?
            .context("missing BASIM001 trailer")?;
        ensure!(sim.blend > 0, "invalid blend prefix");
        sim.validate_extents(payload_end, true)
            .map_err(anyhow::Error::msg)?;

        let mut shared_chunks = BTreeSet::new();
        for track in &sim.snow_tracks {
            if track.frames.len() < 2 {
                continue;
            }
            let mut iter = track.frames.values();
            let Some(first) = iter.next() else { continue };
            let mut common: BTreeSet<u32> = first.chunk_refs.iter().copied().collect();
            for sample in iter {
                if common.is_empty() {
                    break;
                }
                common.retain(|idx| sample.chunk_refs.binary_search(idx).is_ok());
            }
            shared_chunks.extend(common);
        }

        let linked_tails = linked.map_or(0, |i| i.files.len() + 1);
        let mut tails = 2 + linked_tails; // blend and BASIM001 footer
        if !shared_chunks.is_empty() {
            tails += 1; // coalesced shared chunk pool worst-case tail
        }
        if sim.snow_chunks.len() > shared_chunks.len() {
            tails += 1; // coalesced per-lease chunk pool worst-case tail
        }
        for track in &sim.fluid_tracks {
            tails += usize::from(track.index.is_some());
            for scalar in [false, true] {
                tails += track
                    .frames
                    .values()
                    .filter(|s| if scalar { s.scalars.is_some() } else { s.data.is_some() })
                    .take(crate::wire::MAX_UNITS)
                    .count();
            }
        }
        for track in &sim.snow_tracks {
            tails += track
                .frames
                .values()
                .filter(|s| s.data.is_some())
                .take(crate::wire::MAX_UNITS)
                .count();
        }
        for track in &sim.liquid01_tracks {
            tails += track
                .frames
                .values()
                .filter(|s| s.data.is_some())
                .take(crate::wire::MAX_UNITS)
                .count();
        }
        for track in &sim.actor_tracks {
            tails += track
                .frames
                .values()
                .filter(|s| s.is_some())
                .take(crate::wire::MAX_UNITS)
                .count();
        }
        ensure!(
            tails <= crate::manifest::MAX_TAILS,
            "sim projection exceeds descriptor capacity"
        );

        let mut fixed = bytes.len() - (payload_end - sim.blend);
        for track in &sim.fluid_tracks {
            fixed = fixed.saturating_add(track.index.as_ref().map_or(0, Span::len));
        }
        for &idx in &shared_chunks {
            fixed = fixed.saturating_add(sim.snow_chunks[idx as usize].span.len());
        }
        let mut peaks = BTreeMap::<i32, u64>::new();
        for track in &sim.fluid_tracks {
            for (&frame, sample) in &track.frames {
                let size = peaks.entry(frame).or_default();
                for span in sample.data.iter().chain(&sample.scalars) {
                    *size = size.saturating_add(span.len() as u64);
                }
            }
        }
        let mut frame_chunks = BTreeMap::<i32, BTreeSet<u32>>::new();
        for track in &sim.snow_tracks {
            for (&frame, sample) in &track.frames {
                let size = peaks.entry(frame).or_default();
                if let Some(span) = &sample.data {
                    *size = size.saturating_add(span.len() as u64);
                }
                let seen = frame_chunks.entry(frame).or_default();
                for &idx in &sample.chunk_refs {
                    if !shared_chunks.contains(&idx) && seen.insert(idx) {
                        *size = size.saturating_add(sim.snow_chunks[idx as usize].span.len() as u64);
                    }
                }
            }
        }
        for track in &sim.liquid01_tracks {
            for (&frame, sample) in &track.frames {
                let size = peaks.entry(frame).or_default();
                if let Some(span) = &sample.data {
                    *size = size.saturating_add(span.len() as u64);
                }
            }
        }
        for track in &sim.actor_tracks {
            for (&frame, span) in &track.frames {
                let size = peaks.entry(frame).or_default();
                if let Some(span) = span {
                    *size = size.saturating_add(span.len() as u64);
                }
            }
        }
        let sample_peak = peaks.into_values().max().unwrap_or(0);
        let cold_bytes = (fixed as u64)
            .saturating_add(sample_peak)
            .min(bytes.len() as u64);
        Ok(Arc::new(Self {
            blend: sim.blend,
            tracks: Vec::new(),
            sim: Some(SimSlice {
                index: sim,
                shared_chunks,
            }),
            cold_bytes,
            sample_peak,
        }))
    }

    fn project_sim(
        &self,
        slice: &SimSlice,
        source: &Bundle,
        units: &[Unit],
    ) -> Result<Arc<Bundle>> {
        let sim = &slice.index;
        let bytes = source.local_bytes()?;
        let linked = linked::Index::parse(bytes).map_err(anyhow::Error::msg)?;
        let linked_tails = linked.as_ref().map_or(0, |i| i.files.len() + 1);

        let mut lease_chunks = BTreeSet::new();
        let mut base_tails = 2 + linked_tails;
        for track in &sim.fluid_tracks {
            base_tails += usize::from(track.index.is_some());
            for unit in units {
                let s = track
                    .frames
                    .get(&unit.frame)
                    .context("missing fluid frame")?;
                base_tails += usize::from(s.data.is_some()) + usize::from(s.scalars.is_some());
            }
        }
        for track in &sim.snow_tracks {
            for unit in units {
                let s = track
                    .frames
                    .get(&unit.frame)
                    .context("missing snow frame")?;
                base_tails += usize::from(s.data.is_some());
                for &idx in &s.chunk_refs {
                    if !slice.shared_chunks.contains(&idx) {
                        lease_chunks.insert(idx);
                    }
                }
            }
        }
        for track in &sim.liquid01_tracks {
            for unit in units {
                let s = track
                    .frames
                    .get(&unit.frame)
                    .context("missing liquid01 frame")?;
                base_tails += usize::from(s.data.is_some());
            }
        }
        for track in &sim.actor_tracks {
            for unit in units {
                let s = track
                    .frames
                    .get(&unit.frame)
                    .context("missing actor frame")?;
                base_tails += usize::from(s.is_some());
            }
        }

        // Keep every .bchk as its own content-addressed leaf whenever the
        // descriptor's short-leaf budget allows; otherwise coalesce pools into
        // CHUNK_SIZE leaves so arbitrarily large snow caches never hit a cap.
        let shared_list: Vec<u32> = slice.shared_chunks.iter().copied().collect();
        let lease_list: Vec<u32> = lease_chunks.iter().copied().collect();
        let coalesce_shared =
            base_tails + shared_list.len() + lease_list.len() > crate::manifest::MAX_TAILS;
        let shared_tails = if coalesce_shared {
            usize::from(!shared_list.is_empty())
        } else {
            shared_list.len()
        };
        let coalesce_lease =
            base_tails + shared_tails + lease_list.len() > crate::manifest::MAX_TAILS;

        fn remap_span(
            bytes: &[u8],
            mapped: &mut BTreeMap<usize, Span>,
            view: &mut View,
            span: &Span,
        ) -> Span {
            mapped
                .entry(span.start)
                .or_insert_with(|| {
                    let start = view.len;
                    view.add(bytes, span.clone());
                    start..view.len
                })
                .clone()
        }
        fn emit_chunk_pool(
            bytes: &[u8],
            chunks: &[sim_bundle::SnowChunk],
            ids: &[u32],
            coalesce: bool,
            mapped: &mut BTreeMap<usize, Span>,
            view: &mut View,
            out: &mut BTreeMap<u32, Span>,
        ) {
            if !coalesce {
                for &idx in ids {
                    let dst = remap_span(bytes, mapped, view, &chunks[idx as usize].span);
                    out.insert(idx, dst);
                }
                return;
            }
            let mut pool = Vec::new();
            let mut pool_ids = Vec::new();
            for &idx in ids {
                let src = &chunks[idx as usize].span;
                if let Some(existing) = mapped.get(&src.start) {
                    out.insert(idx, existing.clone());
                } else {
                    pool_ids.push((idx, src.start));
                    pool.push(src.clone());
                }
            }
            for ((idx, src_start), dst) in pool_ids.into_iter().zip(view.add_packed(bytes, &pool)) {
                mapped.insert(src_start, dst.clone());
                out.insert(idx, dst);
            }
        }

        let mut view = View::default();
        let mut mapped: BTreeMap<usize, Span> = BTreeMap::new();

        view.add(bytes, 0..sim.blend);
        let mut fluid_tracks: Vec<sim_bundle::FluidTrack> = sim
            .fluid_tracks
            .iter()
            .map(|t| sim_bundle::FluidTrack {
                name: t.name.clone(),
                layer: t.layer,
                index: t
                    .index
                    .as_ref()
                    .map(|s| remap_span(bytes, &mut mapped, &mut view, s)),
                frames: BTreeMap::new(),
            })
            .collect();

        let mut chunk_spans: BTreeMap<u32, Span> = BTreeMap::new();
        emit_chunk_pool(
            bytes,
            &sim.snow_chunks,
            &shared_list,
            coalesce_shared,
            &mut mapped,
            &mut view,
            &mut chunk_spans,
        );

        let prefix = view.parts.len();
        let shared_bytes = view.len;

        emit_chunk_pool(
            bytes,
            &sim.snow_chunks,
            &lease_list,
            coalesce_lease,
            &mut mapped,
            &mut view,
            &mut chunk_spans,
        );

        let mut remap = |span: &Span, view: &mut View| -> Span {
            remap_span(bytes, &mut mapped, view, span)
        };

        for (track, original) in fluid_tracks.iter_mut().zip(&sim.fluid_tracks) {
            for unit in units {
                let mut sample = original
                    .frames
                    .get(&unit.frame)
                    .context("missing fluid frame")?
                    .clone();
                for range in sample.data.iter_mut().chain(&mut sample.scalars) {
                    *range = remap(range, &mut view);
                }
                track.frames.insert(unit.frame, sample);
            }
        }

        // chunk_spans is a BTreeMap keyed by original index; since sim.snow_chunks
        // is strictly sorted by hash, iterating in ascending key order keeps the
        // projected table strictly sorted by hash as well.
        let mut snow_chunks = Vec::with_capacity(chunk_spans.len());
        let mut old_to_new = BTreeMap::new();
        for (old_idx, span) in chunk_spans {
            let new_idx = u32::try_from(snow_chunks.len()).context("snow chunk count overflow")?;
            old_to_new.insert(old_idx, new_idx);
            snow_chunks.push(sim_bundle::SnowChunk {
                hash: sim.snow_chunks[old_idx as usize].hash,
                span,
            });
        }

        let mut snow_tracks = Vec::with_capacity(sim.snow_tracks.len());
        for original in &sim.snow_tracks {
            let mut frames = BTreeMap::new();
            for unit in units {
                let sample = original
                    .frames
                    .get(&unit.frame)
                    .context("missing snow frame")?;
                let data = sample.data.as_ref().map(|s| remap(s, &mut view));
                let chunk_refs = sample
                    .chunk_refs
                    .iter()
                    .map(|old| {
                        old_to_new
                            .get(old)
                            .copied()
                            .context("missing projected snow chunk")
                    })
                    .collect::<Result<Vec<_>>>()?;
                frames.insert(
                    unit.frame,
                    sim_bundle::SnowSample {
                        number: sample.number,
                        data,
                        chunk_refs,
                    },
                );
            }
            snow_tracks.push(sim_bundle::SnowTrack {
                index: original.index,
                target_object: original.target_object.clone(),
                fps: original.fps,
                show_powder_mesh: original.show_powder_mesh,
                mist_density: original.mist_density,
                mist_cell: original.mist_cell,
                snow_material: original.snow_material.clone(),
                flake_material: original.flake_material.clone(),
                powder_material: original.powder_material.clone(),
                frames,
            });
        }

        let mut liquid01_tracks = Vec::with_capacity(sim.liquid01_tracks.len());
        for original in &sim.liquid01_tracks {
            let mut frames = BTreeMap::new();
            for unit in units {
                let sample = original
                    .frames
                    .get(&unit.frame)
                    .context("missing liquid01 frame")?;
                let data = sample.data.as_ref().map(|s| remap(s, &mut view));
                frames.insert(
                    unit.frame,
                    sim_bundle::Liquid01Sample {
                        number: sample.number,
                        data,
                    },
                );
            }
            liquid01_tracks.push(sim_bundle::Liquid01Track {
                index: original.index,
                fps: original.fps,
                body_material: original.body_material.clone(),
                spray_material: original.spray_material.clone(),
                pool_material: original.pool_material.clone(),
                frames,
            });
        }

        let mut actor_tracks = Vec::with_capacity(sim.actor_tracks.len());
        for original in &sim.actor_tracks {
            let mut frames = BTreeMap::new();
            for unit in units {
                let span = original
                    .frames
                    .get(&unit.frame)
                    .context("missing actor frame")?;
                frames.insert(unit.frame, span.as_ref().map(|s| remap(s, &mut view)));
            }
            actor_tracks.push(sim_bundle::ActorTrack {
                entity: original.entity.clone(),
                frames,
            });
        }

        view.sample_bytes = (view.len - shared_bytes) as u64;
        let footer = sim_bundle::SimIndex {
            blend: sim.blend,
            fluid_tracks,
            snow_chunks,
            snow_tracks,
            liquid01_tracks,
            actor_tracks,
        }
        .encode_trailer()
        .map_err(anyhow::Error::msg)?;
        view.footer(footer);
        finalize_projection(source, bytes, linked, view, prefix)
    }

    /// Project ONLY the static base scene (base `.blend` + optional linked
    /// masters + empty-frame `BASIM001`/`BAFLUID1` metadata without per-frame
    /// dynamic payloads). Workers stage and open this base ONCE per job; each
    /// leased chunk then receives only a lightweight delta sim-slice via
    /// [`Self::project_delta`].
    pub fn project_base(&self, source: &Bundle) -> Result<Arc<Bundle>> {
        let bytes = source.local_bytes()?;
        let linked = linked::Index::parse(bytes).map_err(anyhow::Error::msg)?;
        let mut view = View::default();
        if let Some(slice) = &self.sim {
            let sim = &slice.index;
            view.add(bytes, 0..sim.blend);
            let mut mapped: BTreeMap<usize, Span> = BTreeMap::new();
            let mut remap = |span: &Span, view: &mut View| -> Span {
                mapped
                    .entry(span.start)
                    .or_insert_with(|| {
                        let start = view.len;
                        view.add(bytes, span.clone());
                        start..view.len
                    })
                    .clone()
            };
            let fluid_tracks: Vec<sim_bundle::FluidTrack> = sim
                .fluid_tracks
                .iter()
                .map(|t| sim_bundle::FluidTrack {
                    name: t.name.clone(),
                    layer: t.layer,
                    index: t.index.as_ref().map(|s| remap(s, &mut view)),
                    frames: BTreeMap::new(),
                })
                .collect();
            let shared_list: Vec<u32> = slice.shared_chunks.iter().copied().collect();
            let linked_tails = linked.as_ref().map_or(0, |i| i.files.len() + 1);
            let base_tails = 2
                + linked_tails
                + sim
                    .fluid_tracks
                    .iter()
                    .filter(|t| t.index.is_some())
                    .count();
            let coalesce_shared = base_tails + shared_list.len() > crate::manifest::MAX_TAILS;
            let mut chunk_spans: BTreeMap<u32, Span> = BTreeMap::new();
            if !coalesce_shared {
                for &idx in &shared_list {
                    let dst = remap(&sim.snow_chunks[idx as usize].span, &mut view);
                    chunk_spans.insert(idx, dst);
                }
            } else {
                let mut pool = Vec::new();
                let mut pool_ids = Vec::new();
                for &idx in &shared_list {
                    let src = &sim.snow_chunks[idx as usize].span;
                    if let Some(existing) = mapped.get(&src.start) {
                        chunk_spans.insert(idx, existing.clone());
                    } else {
                        pool_ids.push((idx, src.start));
                        pool.push(src.clone());
                    }
                }
                for ((idx, src_start), dst) in
                    pool_ids.into_iter().zip(view.add_packed(bytes, &pool))
                {
                    mapped.insert(src_start, dst.clone());
                    chunk_spans.insert(idx, dst);
                }
            }
            let snow_chunks: Vec<sim_bundle::SnowChunk> = chunk_spans
                .into_iter()
                .map(|(old_idx, span)| sim_bundle::SnowChunk {
                    hash: sim.snow_chunks[old_idx as usize].hash,
                    span,
                })
                .collect();
            let snow_tracks: Vec<sim_bundle::SnowTrack> = sim
                .snow_tracks
                .iter()
                .map(|t| sim_bundle::SnowTrack {
                    index: t.index,
                    target_object: t.target_object.clone(),
                    fps: t.fps,
                    show_powder_mesh: t.show_powder_mesh,
                    mist_density: t.mist_density,
                    mist_cell: t.mist_cell,
                    snow_material: t.snow_material.clone(),
                    flake_material: t.flake_material.clone(),
                    powder_material: t.powder_material.clone(),
                    frames: BTreeMap::new(),
                })
                .collect();
            let liquid01_tracks: Vec<sim_bundle::Liquid01Track> = sim
                .liquid01_tracks
                .iter()
                .map(|t| sim_bundle::Liquid01Track {
                    index: t.index,
                    fps: t.fps,
                    body_material: t.body_material.clone(),
                    spray_material: t.spray_material.clone(),
                    pool_material: t.pool_material.clone(),
                    frames: BTreeMap::new(),
                })
                .collect();
            let actor_tracks: Vec<sim_bundle::ActorTrack> = sim
                .actor_tracks
                .iter()
                .map(|t| sim_bundle::ActorTrack {
                    entity: t.entity.clone(),
                    frames: BTreeMap::new(),
                })
                .collect();
            let prefix = view.parts.len();
            let footer = sim_bundle::SimIndex {
                blend: sim.blend,
                fluid_tracks,
                snow_chunks,
                snow_tracks,
                liquid01_tracks,
                actor_tracks,
            }
            .encode_trailer()
            .map_err(anyhow::Error::msg)?;
            view.footer(footer);
            return finalize_projection(source, bytes, linked, view, prefix);
        }
        let mut mapped: BTreeMap<usize, Span> = BTreeMap::new();
        let mut remap = |span: &Span, view: &mut View| -> Span {
            mapped
                .entry(span.start)
                .or_insert_with(|| {
                    let start = view.len;
                    view.add(bytes, span.clone());
                    start..view.len
                })
                .clone()
        };
        view.add(bytes, 0..self.blend);
        let tracks = self
            .tracks
            .iter()
            .map(|t| Track {
                name: t.name.clone(),
                layer: t.layer.clone(),
                index: t.index.as_ref().map(|s| remap(s, &mut view)),
                frames: BTreeMap::new(),
            })
            .collect::<Vec<_>>();
        let prefix = view.parts.len();
        let mut footer = serde_json::to_vec(&Self {
            sim: None,
            cold_bytes: 0,
            sample_peak: 0,
            blend: self.blend,
            tracks,
        })?;
        ensure!(footer.len() <= MAX_INDEX, "fluid index too large");
        footer.extend_from_slice(&(footer.len() as u32).to_le_bytes());
        footer.extend_from_slice(MAGIC);
        view.footer(footer);
        finalize_projection(source, bytes, linked, view, prefix)
    }

    /// Project ONLY the per-lease dynamic simulation extents for `units` with
    /// `blend = 0` (zero base `.blend` bytes, zero linked masters, zero
    /// extensions). Static snow chunks that are already present in the base
    /// offer are omitted when `include_shared` is false; otherwise they are
    /// included so the slice is completely self-contained for sidecar binding.
    pub fn project_delta(&self, source: &Bundle, units: &[Unit]) -> Result<Arc<Bundle>> {
        let bytes = source.local_bytes()?;
        let mut view = View::default();
        let mut mapped: BTreeMap<usize, Span> = BTreeMap::new();
        if let Some(slice) = &self.sim {
            let sim = &slice.index;
            let mut needed_chunks = BTreeSet::new();
            let mut base_tails = 1usize; // BASIM001 footer
            for track in &sim.fluid_tracks {
                base_tails += usize::from(track.index.is_some());
                for unit in units {
                    let s = track
                        .frames
                        .get(&unit.frame)
                        .context("missing fluid frame")?;
                    base_tails += usize::from(s.data.is_some()) + usize::from(s.scalars.is_some());
                }
            }
            for track in &sim.snow_tracks {
                for unit in units {
                    let s = track
                        .frames
                        .get(&unit.frame)
                        .context("missing snow frame")?;
                    base_tails += usize::from(s.data.is_some());
                    for &idx in &s.chunk_refs {
                        if !slice.shared_chunks.contains(&idx) {
                            needed_chunks.insert(idx);
                        }
                    }
                }
            }
            for track in &sim.liquid01_tracks {
                for unit in units {
                    let s = track
                        .frames
                        .get(&unit.frame)
                        .context("missing liquid01 frame")?;
                    base_tails += usize::from(s.data.is_some());
                }
            }
            for track in &sim.actor_tracks {
                for unit in units {
                    let s = track
                        .frames
                        .get(&unit.frame)
                        .context("missing actor frame")?;
                    base_tails += usize::from(s.is_some());
                }
            }

            let lease_list: Vec<u32> = needed_chunks.iter().copied().collect();
            let coalesce_lease = base_tails + lease_list.len() > crate::manifest::MAX_TAILS;

            fn remap_span(
                bytes: &[u8],
                mapped: &mut BTreeMap<usize, Span>,
                view: &mut View,
                span: &Span,
            ) -> Span {
                mapped
                    .entry(span.start)
                    .or_insert_with(|| {
                        let start = view.len;
                        view.add(bytes, span.clone());
                        start..view.len
                    })
                    .clone()
            }

            let mut fluid_tracks: Vec<sim_bundle::FluidTrack> = sim
                .fluid_tracks
                .iter()
                .map(|t| sim_bundle::FluidTrack {
                    name: t.name.clone(),
                    layer: t.layer,
                    index: t
                        .index
                        .as_ref()
                        .map(|s| remap_span(bytes, &mut mapped, &mut view, s)),
                    frames: BTreeMap::new(),
                })
                .collect();

            let mut chunk_spans: BTreeMap<u32, Span> = BTreeMap::new();
            if !coalesce_lease {
                for &idx in &lease_list {
                    let dst = remap_span(bytes, &mut mapped, &mut view, &sim.snow_chunks[idx as usize].span);
                    chunk_spans.insert(idx, dst);
                }
            } else {
                let mut pool = Vec::new();
                let mut pool_ids = Vec::new();
                for &idx in &lease_list {
                    let src = &sim.snow_chunks[idx as usize].span;
                    if let Some(existing) = mapped.get(&src.start) {
                        chunk_spans.insert(idx, existing.clone());
                    } else {
                        pool_ids.push((idx, src.start));
                        pool.push(src.clone());
                    }
                }
                for ((idx, src_start), dst) in
                    pool_ids.into_iter().zip(view.add_packed(bytes, &pool))
                {
                    mapped.insert(src_start, dst.clone());
                    chunk_spans.insert(idx, dst);
                }
            }

            let mut remap = |span: &Span, view: &mut View| -> Span {
                remap_span(bytes, &mut mapped, view, span)
            };

            for (track, original) in fluid_tracks.iter_mut().zip(&sim.fluid_tracks) {
                for unit in units {
                    let mut sample = original
                        .frames
                        .get(&unit.frame)
                        .context("missing fluid frame")?
                        .clone();
                    for range in sample.data.iter_mut().chain(&mut sample.scalars) {
                        *range = remap(range, &mut view);
                    }
                    track.frames.insert(unit.frame, sample);
                }
            }

            let mut snow_chunks = Vec::with_capacity(chunk_spans.len());
            let mut old_to_new = BTreeMap::new();
            for (old_idx, span) in chunk_spans {
                let new_idx =
                    u32::try_from(snow_chunks.len()).context("snow chunk count overflow")?;
                old_to_new.insert(old_idx, new_idx);
                snow_chunks.push(sim_bundle::SnowChunk {
                    hash: sim.snow_chunks[old_idx as usize].hash,
                    span,
                });
            }

            let mut snow_tracks = Vec::with_capacity(sim.snow_tracks.len());
            for original in &sim.snow_tracks {
                let mut frames = BTreeMap::new();
                for unit in units {
                    let sample = original
                        .frames
                        .get(&unit.frame)
                        .context("missing snow frame")?;
                    let data = sample.data.as_ref().map(|s| remap(s, &mut view));
                    // Only reference non-shared chunks in the delta index; the
                    // render child resolves shared static chunks from the base
                    // bundle's snow_chunks table by content hash.
                    let chunk_refs = sample
                        .chunk_refs
                        .iter()
                        .filter_map(|old| old_to_new.get(old).copied())
                        .collect::<Vec<_>>();
                    frames.insert(
                        unit.frame,
                        sim_bundle::SnowSample {
                            number: sample.number,
                            data,
                            chunk_refs,
                        },
                    );
                }
                snow_tracks.push(sim_bundle::SnowTrack {
                    index: original.index,
                    target_object: original.target_object.clone(),
                    fps: original.fps,
                    show_powder_mesh: original.show_powder_mesh,
                    mist_density: original.mist_density,
                    mist_cell: original.mist_cell,
                    snow_material: original.snow_material.clone(),
                    flake_material: original.flake_material.clone(),
                    powder_material: original.powder_material.clone(),
                    frames,
                });
            }

            let mut liquid01_tracks = Vec::with_capacity(sim.liquid01_tracks.len());
            for original in &sim.liquid01_tracks {
                let mut frames = BTreeMap::new();
                for unit in units {
                    let sample = original
                        .frames
                        .get(&unit.frame)
                        .context("missing liquid01 frame")?;
                    let data = sample.data.as_ref().map(|s| remap(s, &mut view));
                    frames.insert(
                        unit.frame,
                        sim_bundle::Liquid01Sample {
                            number: sample.number,
                            data,
                        },
                    );
                }
                liquid01_tracks.push(sim_bundle::Liquid01Track {
                    index: original.index,
                    fps: original.fps,
                    body_material: original.body_material.clone(),
                    spray_material: original.spray_material.clone(),
                    pool_material: original.pool_material.clone(),
                    frames,
                });
            }

            let mut actor_tracks = Vec::with_capacity(sim.actor_tracks.len());
            for original in &sim.actor_tracks {
                let mut frames = BTreeMap::new();
                for unit in units {
                    let span = original
                        .frames
                        .get(&unit.frame)
                        .context("missing actor frame")?;
                    frames.insert(unit.frame, span.as_ref().map(|s| remap(s, &mut view)));
                }
                actor_tracks.push(sim_bundle::ActorTrack {
                    entity: original.entity.clone(),
                    frames,
                });
            }

            view.sample_bytes = view.len as u64;
            let footer = sim_bundle::SimIndex {
                blend: 0,
                fluid_tracks,
                snow_chunks,
                snow_tracks,
                liquid01_tracks,
                actor_tracks,
            }
            .encode_trailer()
            .map_err(anyhow::Error::msg)?;
            view.footer(footer);
            return finalize_projection(source, bytes, None, view, 0);
        }

        let mut remap = |span: &Span, view: &mut View| -> Span {
            mapped
                .entry(span.start)
                .or_insert_with(|| {
                    let start = view.len;
                    view.add(bytes, span.clone());
                    start..view.len
                })
                .clone()
        };
        let mut tracks = self
            .tracks
            .iter()
            .map(|t| Track {
                name: t.name.clone(),
                layer: t.layer.clone(),
                index: t.index.as_ref().map(|s| remap(s, &mut view)),
                frames: BTreeMap::new(),
            })
            .collect::<Vec<_>>();
        for (track, original) in tracks.iter_mut().zip(&self.tracks) {
            for unit in units {
                let mut sample = original
                    .frames
                    .get(&unit.frame)
                    .context("missing fluid frame")?
                    .clone();
                for range in sample.data.iter_mut().chain(&mut sample.scalars) {
                    *range = remap(range, &mut view);
                }
                track.frames.insert(unit.frame, sample);
            }
        }
        view.sample_bytes = view.len as u64;
        let mut footer = serde_json::to_vec(&Self {
            sim: None,
            cold_bytes: 0,
            sample_peak: 0,
            blend: 0,
            tracks,
        })?;
        ensure!(footer.len() <= MAX_INDEX, "fluid index too large");
        footer.extend_from_slice(&(footer.len() as u32).to_le_bytes());
        footer.extend_from_slice(MAGIC);
        view.footer(footer);
        finalize_projection(source, bytes, None, view, 0)
    }

    pub fn project(&self, source: &Bundle, units: &[Unit]) -> Result<Arc<Bundle>> {
        if let Some(slice) = &self.sim {
            return self.project_sim(slice, source, units);
        }
        let bytes = source.local_bytes()?;
        let linked = linked::Index::parse(bytes).map_err(anyhow::Error::msg)?;
        let mut view = View::default();
        let mut mapped = BTreeMap::new();
        let mut remap = |span: &Span, view: &mut View| -> Span {
            mapped
                .entry(span.start)
                .or_insert_with(|| {
                    let start = view.len;
                    view.add(bytes, span.clone());
                    start..view.len
                })
                .clone()
        };
        view.add(bytes, 0..self.blend);
        let mut tracks = self
            .tracks
            .iter()
            .map(|t| Track {
                name: t.name.clone(),
                layer: t.layer.clone(),
                index: t.index.as_ref().map(|s| remap(s, &mut view)),
                frames: BTreeMap::new(),
            })
            .collect::<Vec<_>>();
        let prefix = view.parts.len();
        let shared_bytes = view.len;
        for (track, original) in tracks.iter_mut().zip(&self.tracks) {
            for unit in units {
                let mut sample = original
                    .frames
                    .get(&unit.frame)
                    .context("missing fluid frame")?
                    .clone();
                for range in sample.data.iter_mut().chain(&mut sample.scalars) {
                    *range = remap(range, &mut view);
                }
                track.frames.insert(unit.frame, sample);
            }
        }
        view.sample_bytes = (view.len - shared_bytes) as u64;
        let mut footer = serde_json::to_vec(&Self {
            sim: None,
            cold_bytes: 0,
            sample_peak: 0,
            blend: self.blend,
            tracks,
        })?;
        ensure!(footer.len() <= MAX_INDEX, "fluid index too large");
        footer.extend_from_slice(&(footer.len() as u32).to_le_bytes());
        footer.extend_from_slice(MAGIC);
        view.footer(footer);
        finalize_projection(source, bytes, linked, view, prefix)
    }
}

fn finalize_projection(
    source: &Bundle,
    bytes: &[u8],
    linked: Option<linked::Index>,
    mut view: View,
    prefix: usize,
) -> Result<Arc<Bundle>> {
    let assets = view.parts.len();
    let is_linked = linked.is_some();
    if let Some(mut index) = linked {
        let mut pos = index.scene_len;
        index.scene_len = view.len;
        for (_, len) in &index.files {
            view.add(bytes, pos..pos + len);
            pos += len;
        }
        view.footer(index.footer(view.len).map_err(anyhow::Error::msg)?);
    }
    view.shared = (
        prefix as u32,
        assets as u32,
        if is_linked {
            view.parts.len() as u32 - 1
        } else {
            assets as u32
        },
    );
    let mut hash = Sha256::new();
    let mut chunks = Vec::with_capacity(view.parts.len());
    for index in 0..view.parts.len() {
        let data = view.leaf(bytes, index)?;
        hash.update(data);
        chunks.push(Chunk::new(data));
    }
    let digest: Hash = hash.finalize().into();
    let manifest = Manifest::projected(
        chunks,
        view.len as u64,
        digest,
        source.manifest.recipe,
        is_linked,
    )?;
    let descriptor = manifest.encode()?;
    Ok(Arc::new(Bundle {
        scene: source.scene.clone(),
        manifest,
        digest: crate::sha256(&descriptor),
        descriptor,
        view: Some(Arc::new(view)),
        ext_tail: None,
    }))
}

enum Part {
    Source(Span),
    Footer(Vec<u8>),
}

#[derive(Default)]
pub(crate) struct View {
    parts: Vec<Part>,
    len: usize,
    pub shared: (u32, u32, u32),
    pub sample_bytes: u64,
}

impl View {
    fn add(&mut self, bytes: &[u8], span: Span) {
        let mut pos = span.start;
        for leaf in bytes[span].chunks(CHUNK_SIZE as usize) {
            self.parts.push(Part::Source(pos..pos + leaf.len()));
            pos += leaf.len();
            self.len += leaf.len();
        }
    }
    /// Append `spans` packed into full `CHUNK_SIZE` leaves (at most one short
    /// tail total), returning each input span's projected byte range.
    fn add_packed(&mut self, bytes: &[u8], spans: &[Span]) -> Vec<Span> {
        if spans.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(spans.len());
        let contiguous = spans.windows(2).all(|w| w[0].end == w[1].start);
        if contiguous {
            let mut cursor = self.len;
            for s in spans {
                out.push(cursor..cursor + s.len());
                cursor += s.len();
            }
            self.add(bytes, spans[0].start..spans[spans.len() - 1].end);
            return out;
        }
        let cap = CHUNK_SIZE as usize;
        let mut buf = Vec::new();
        for s in spans {
            let start = self.len;
            let mut rest = &bytes[s.clone()];
            while !rest.is_empty() {
                let room = cap - buf.len();
                let take = rest.len().min(room);
                buf.extend_from_slice(&rest[..take]);
                rest = &rest[take..];
                if buf.len() == cap {
                    self.parts.push(Part::Footer(std::mem::take(&mut buf)));
                }
            }
            self.len += s.len();
            out.push(start..self.len);
        }
        if !buf.is_empty() {
            self.parts.push(Part::Footer(buf));
        }
        out
    }
    fn footer(&mut self, data: Vec<u8>) {
        self.len += data.len();
        self.parts.extend(
            data.chunks(CHUNK_SIZE as usize)
                .map(|s| Part::Footer(s.to_vec())),
        );
    }
    /// Return every `(raw_span, chunk)` leaf backed directly by the source
    /// scene buffer (excluding synthesized footer/coalesced leaves).
    pub(crate) fn source_chunks(
        &self,
        manifest: &Manifest,
    ) -> Vec<(std::ops::Range<usize>, Chunk)> {
        self.parts
            .iter()
            .enumerate()
            .filter_map(|(i, part)| match part {
                Part::Source(span) => manifest.chunks.get(i).map(|&c| (span.clone(), c)),
                Part::Footer(_) => None,
            })
            .collect()
    }
    pub fn leaf<'a>(&'a self, bytes: &'a [u8], index: usize) -> Result<&'a [u8]> {
        Ok(
            match self.parts.get(index).context("invalid projected leaf")? {
                Part::Source(span) => &bytes[span.clone()],
                Part::Footer(data) => data,
            },
        )
    }
}

/// Test-only projection result for a `BASIM001` or `BAFLUID1` scene bundle.
#[cfg(feature = "test-hooks")]
#[derive(Debug, Clone)]
pub struct ProjectedSimBundle {
    pub shared: (u32, u32, u32),
    pub sample_bytes: u64,
    pub chunk_blake3: Vec<[u8; 32]>,
    pub wire: Vec<u8>,
}

/// Test-only entry point driving `slices::Index::parse` and `Index::project`.
#[cfg(feature = "test-hooks")]
pub fn test_project_sim_bundle(data: Vec<u8>, frames: &[i32]) -> Result<ProjectedSimBundle> {
    use crate::{Device, Product, Recipe};
    let recipe = Recipe {
        device: Device::Cpu,
        product: Product::Sequence,
        width: 32,
        height: 32,
        samples: 1,
        percentage: 100,
    };
    let index = Index::parse(&data)?.context("scene bundle has no sim trailer")?;
    let manifest = Manifest::from_bytes(&data, recipe)?;
    let descriptor = manifest.encode()?;
    let source = Bundle {
        scene: crate::broker::SceneBacking::Local(Arc::new(data)),
        manifest,
        digest: crate::sha256(&descriptor),
        descriptor,
        view: None,
        ext_tail: None,
    };
    let units: Vec<Unit> = frames
        .iter()
        .enumerate()
        .map(|(i, &frame)| Unit {
            frame,
            ordinal: i as u32,
            recipe_index: 0,
        })
        .collect();
    let projected = index.project(&source, &units)?;
    let view = projected.view.as_ref().context("missing projected view")?;
    let mut wire = Vec::new();
    let mut chunk_blake3 = Vec::with_capacity(projected.manifest.chunks.len());
    for (i, ch) in projected.manifest.chunks.iter().enumerate() {
        chunk_blake3.push(ch.blake3);
        wire.extend_from_slice(view.leaf(source.local_bytes()?, i)?);
    }
    Ok(ProjectedSimBundle {
        shared: view.shared,
        sample_bytes: view.sample_bytes,
        chunk_blake3,
        wire,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Device, Product, Recipe};

    fn unit(frame: i32) -> Unit {
        Unit {
            frame,
            ordinal: (frame - 1) as u32,
            recipe_index: 0,
        }
    }

    fn bytes(malformed: bool) -> Result<Vec<u8>> {
        let mut data = b"BLENDER".to_vec();
        let mut frames = BTreeMap::new();
        for i in 1..=20 {
            let start = data.len();
            // A BFLD v1 triangle, plus its normal/velocity columns.
            data.extend(b"BFLD");
            for word in [1, i, 3, 3, 0] {
                data.extend(u32::to_le_bytes(word));
            }
            for v in [0f32, 0., 0., 1., 0., 0., 0., 1., 0.] {
                data.extend(v.to_le_bytes());
            }
            data.extend([0; 72]);
            for vertex in [0u32, 1, 2] {
                data.extend(vertex.to_le_bytes());
            }
            frames.insert(
                i as i32,
                Sample {
                    number: i,
                    data: Some(start..data.len()),
                    scalars: None,
                },
            );
        }
        if malformed {
            frames.get_mut(&7).unwrap().data.as_mut().unwrap().start -= 1;
        }
        let track = Track {
            name: "Water".into(),
            layer: "liquid".into(),
            index: None,
            frames,
        };
        let metadata = serde_json::to_vec(&Index {
            sim: None,
            cold_bytes: 0,
            sample_peak: 0,
            blend: 7,
            tracks: vec![track],
        })?;
        data.extend(&metadata);
        data.extend((metadata.len() as u32).to_le_bytes());
        data.extend(MAGIC);
        Ok(data)
    }

    #[test]
    fn price_shared_input_once_and_reject_too_many_tails_before_dispatch() -> Result<()> {
        let data = bytes(false)?;
        let index = Index::parse(&data)?.unwrap();
        let full = data.len() as u64;
        assert_eq!(index.estimate(false, 1, full), full - 19 * 144);
        assert_eq!(index.estimate(true, 2, full), 288);
        // Many separate sample cuts can overflow the descriptor even
        // when the original, unprojected scene is only a few KiB.
        let mut data = b"BLENDER".to_vec();
        let tracks = (0..200)
            .map(|i| {
                let frames = (1..=64)
                    .map(|n| {
                        let start = data.len();
                        data.push(n);
                        (
                            i32::from(n),
                            Sample {
                                number: n.into(),
                                data: Some(start..start + 1),
                                scalars: None,
                            },
                        )
                    })
                    .collect();
                Track {
                    name: i.to_string(),
                    layer: "liquid".into(),
                    index: None,
                    frames,
                }
            })
            .collect();
        let metadata = serde_json::to_vec(&Index {
            blend: 7,
            tracks,
            sim: None,
            cold_bytes: 0,
            sample_peak: 0,
        })?;
        data.extend(&metadata);
        data.extend((metadata.len() as u32).to_le_bytes());
        data.extend(MAGIC);
        assert!(
            Index::parse(&data)
                .err()
                .unwrap()
                .to_string()
                .contains("descriptor capacity")
        );
        Ok(())
    }

    #[test]
    fn two_of_twenty_fluid_samples_and_only_their_spans() -> Result<()> {
        assert!(Index::parse(&bytes(true)?).is_err());
        let recipe = Recipe {
            device: Device::Cpu,
            product: Product::Sequence,
            width: 32,
            height: 32,
            samples: 1,
            percentage: 100,
        };
        for linked in [false, true] {
            let mut data = bytes(false)?;
            if linked {
                let index = linked::Index {
                    scene: "s.blend".into(),
                    scene_len: data.len(),
                    files: vec![("master.blend".into(), 8)],
                };
                data.extend(b"master!!");
                data.extend(index.footer(data.len()).unwrap());
            }
            let index = Index::parse(&data)?.unwrap();
            let manifest = Manifest::from_bytes(&data, recipe)?;
            let descriptor = manifest.encode()?;
            let source = Bundle {
                scene: crate::broker::SceneBacking::Local(Arc::new(data)),
                manifest,
                digest: crate::sha256(&descriptor),
                descriptor,
                view: None,
        ext_tail: None,
            };
            assert!(index.project(&source, &[unit(21)]).is_err());
            let projected = index.project(&source, &[unit(9), unit(10)])?;
            let view = projected.view.as_ref().unwrap();
            let mut wire = vec![];
            for i in 0..projected.manifest.chunks.len() {
                wire.extend(view.leaf(source.local_bytes()?, i)?);
            }
            Manifest::decode(&projected.descriptor)?.verify(&wire)?;
            let parsed = Index::parse(&wire)?.unwrap();
            let track = &parsed.tracks[0];
            assert_eq!(track.frames.keys().copied().collect::<Vec<_>>(), [9, 10]);
            for frame in [9, 10] {
                let bytes = &wire[track.frames[&frame].data.clone().unwrap()];
                assert_eq!(u32::from_le_bytes(bytes[8..12].try_into()?), frame as u32);
            }
            assert_eq!(view.sample_bytes * 10, 20 * 144);
            assert!(
                view.leaf(source.local_bytes()?, view.parts.len())
                    .is_err()
            );
        }
        Ok(())
    }

    #[test]
    fn basim001_projects_shared_snow_chunks_once_and_bfluid01_per_lease() -> Result<()> {
        let mut data = b"BLENDER_SCENE".to_vec();
        let blend = data.len();
        let mut push = |payload: &[u8]| -> Span {
            let start = data.len();
            data.extend_from_slice(payload);
            start..data.len()
        };
        // Chunk 0: static hillside shared by all 4 frames.
        // Chunks 1..=4: per-frame dynamic footprint chunks.
        let mut snow_chunks = Vec::new();
        let static_payload = vec![0x42u8; 4096];
        let static_span = push(&static_payload);
        snow_chunks.push(sim_bundle::SnowChunk {
            hash: [0u8; 32],
            span: static_span,
        });
        for f in 1u8..=4 {
            let span = push(&vec![f; 256]);
            snow_chunks.push(sim_bundle::SnowChunk {
                hash: [f; 32],
                span,
            });
        }
        let mut snow_frames = BTreeMap::new();
        let mut liq_frames = BTreeMap::new();
        for f in 1u32..=4 {
            let s_span = push(format!("BSNOW002_HDR_{f}").as_bytes());
            snow_frames.insert(
                f as i32,
                sim_bundle::SnowSample {
                    number: f,
                    data: Some(s_span),
                    chunk_refs: vec![0, f],
                },
            );
            let l_span = push(format!("BFLUID01_FRM_{f}").as_bytes());
            liq_frames.insert(
                f as i32,
                sim_bundle::Liquid01Sample {
                    number: f,
                    data: Some(l_span),
                },
            );
        }
        let sim = sim_bundle::SimIndex {
            blend,
            fluid_tracks: vec![],
            snow_chunks,
            snow_tracks: vec![sim_bundle::SnowTrack {
                index: 0,
                target_object: String::new(),
                fps: 24.0,
                show_powder_mesh: true,
                mist_density: 0.0,
                mist_cell: 0.1,
                snow_material: "Snow.Look".into(),
                flake_material: "Snow.Flake".into(),
                powder_material: "Snow.Flake".into(),
                frames: snow_frames,
            }],
            liquid01_tracks: vec![sim_bundle::Liquid01Track {
                index: 0,
                fps: 24.0,
                body_material: "Liquid.0.Body".into(),
                spray_material: "Liquid.0.Spray".into(),
                pool_material: "Liquid.0.Pool".into(),
                frames: liq_frames,
            }],
            actor_tracks: vec![],
        };
        data.extend(sim.encode_trailer().map_err(anyhow::Error::msg)?);
        let recipe = Recipe {
            device: Device::Cpu,
            product: Product::Sequence,
            width: 32,
            height: 32,
            samples: 1,
            percentage: 100,
        };
        let index = Index::parse(&data)?.unwrap();
        let manifest = Manifest::from_bytes(&data, recipe)?;
        let descriptor = manifest.encode()?;
        let source = Bundle {
            scene: crate::broker::SceneBacking::Local(Arc::new(data)),
            manifest,
            digest: crate::sha256(&descriptor),
            descriptor,
            view: None,
        ext_tail: None,
        };

        let p1 = index.project(&source, &[unit(1)])?;
        let p3 = index.project(&source, &[unit(3), unit(4)])?;
        let v1 = p1.view.as_ref().unwrap();
        let v3 = p3.view.as_ref().unwrap();
        // Shared prefix holds [blend, static_hillside_chunk] with identical BLAKE3 CAS keys!
        assert_eq!(v1.shared.0, 2);
        assert_eq!(v3.shared.0, 2);
        assert_eq!(p1.manifest.chunks[0].blake3, p3.manifest.chunks[0].blake3);
        assert_eq!(p1.manifest.chunks[1].blake3, p3.manifest.chunks[1].blake3);
        assert_eq!(
            p1.manifest.chunks[1].blake3,
            *blake3::hash(&static_payload).as_bytes()
        );

        // Verify projected wire bytes decode cleanly and omit unleased frames/chunks.
        let mut wire = Vec::new();
        for i in 0..p3.manifest.chunks.len() {
            wire.extend(v3.leaf(source.local_bytes()?, i)?);
        }
        Manifest::decode(&p3.descriptor)?.verify(&wire)?;
        let (parsed, payload_end) = sim_bundle::SimIndex::parse_from_scene(&wire)
            .map_err(anyhow::Error::msg)?
            .unwrap();
        parsed
            .validate_extents(payload_end, true)
            .map_err(anyhow::Error::msg)?;
        assert_eq!(parsed.snow_chunks.len(), 3); // static + frame 3 + frame 4
        assert!(parsed.find_snow_chunk(&[0; 32]).is_some());
        assert!(parsed.find_snow_chunk(&[1; 32]).is_none());
        assert!(parsed.find_snow_chunk(&[2; 32]).is_none());
        assert_eq!(
            &wire[parsed.find_snow_chunk(&[3; 32]).unwrap().clone()],
            &vec![3u8; 256][..]
        );
        assert_eq!(
            parsed.liquid01_tracks[0]
                .frames
                .keys()
                .copied()
                .collect::<Vec<_>>(),
            vec![3, 4]
        );
        // Warm estimate charges only dynamic per-frame bytes, never the static hillside.
        assert_eq!(index.estimate(true, 1, source.manifest.len), 256 + 14 + 14);
        Ok(())
    }

    #[test]
    fn basim001_coalesces_snow_chunks_beyond_max_tails() -> Result<()> {
        let count = crate::manifest::MAX_TAILS + 64;
        let mut data = b"BLENDER".to_vec();
        let blend = data.len();
        let mut snow_chunks = Vec::with_capacity(count);
        let mut refs = Vec::with_capacity(count);
        for i in 0..count {
            let mut hash = [0u8; 32];
            hash[28..32].copy_from_slice(&(i as u32).to_be_bytes());
            let start = data.len();
            data.extend_from_slice(&[0u8, (i & 0xff) as u8]);
            snow_chunks.push(sim_bundle::SnowChunk {
                hash,
                span: start..data.len(),
            });
            refs.push(i as u32);
        }
        let mut frames = BTreeMap::new();
        for f in 1..=2 {
            let start = data.len();
            data.extend_from_slice(b"BSNOW002");
            frames.insert(
                f,
                sim_bundle::SnowSample {
                    number: f as u32,
                    data: Some(start..data.len()),
                    chunk_refs: refs.clone(),
                },
            );
        }
        let sim = sim_bundle::SimIndex {
            blend,
            fluid_tracks: vec![],
            snow_chunks,
            snow_tracks: vec![sim_bundle::SnowTrack {
                index: 0,
                target_object: String::new(),
                fps: 24.0,
                show_powder_mesh: false,
                mist_density: 0.0,
                mist_cell: 0.0,
                snow_material: String::new(),
                flake_material: String::new(),
                powder_material: String::new(),
                frames,
            }],
            liquid01_tracks: vec![],
            actor_tracks: vec![],
        };
        data.extend(sim.encode_trailer().map_err(anyhow::Error::msg)?);
        let recipe = Recipe {
            device: Device::Cpu,
            product: Product::Sequence,
            width: 32,
            height: 32,
            samples: 1,
            percentage: 100,
        };
        let index = Index::parse(&data)?.unwrap();
        let manifest = Manifest::from_bytes(&data, recipe)?;
        let descriptor = manifest.encode()?;
        let source = Bundle {
            scene: crate::broker::SceneBacking::Local(Arc::new(data)),
            manifest,
            digest: crate::sha256(&descriptor),
            descriptor,
            view: None,
        ext_tail: None,
        };
        let projected = index.project(&source, &[unit(1)])?;
        let view = projected.view.as_ref().unwrap();
        let mut wire = Vec::new();
        for i in 0..projected.manifest.chunks.len() {
            wire.extend(view.leaf(source.local_bytes()?, i)?);
        }
        Manifest::decode(&projected.descriptor)?.verify(&wire)?;
        let (parsed, payload_end) = sim_bundle::SimIndex::parse_from_scene(&wire)
            .map_err(anyhow::Error::msg)?
            .unwrap();
        parsed
            .validate_extents(payload_end, true)
            .map_err(anyhow::Error::msg)?;
        assert_eq!(parsed.snow_chunks.len(), count);
        Ok(())
    }

    #[test]
    fn projects_actor_tracks_for_leased_frames_only() -> Result<()> {
        let mut data = b"BLENDER-ACTOR".to_vec();
        let blend = data.len();
        let f2 = b"eval-frame-2".to_vec();
        let f3 = b"eval-frame-3".to_vec();
        let s2 = data.len()..data.len() + f2.len();
        data.extend_from_slice(&f2);
        let s3 = data.len()..data.len() + f3.len();
        data.extend_from_slice(&f3);
        let mut frames = BTreeMap::new();
        frames.insert(1, None);
        frames.insert(2, Some(s2.clone()));
        frames.insert(3, Some(s3));
        frames.insert(4, Some(s2));
        let sim = sim_bundle::SimIndex {
            blend,
            fluid_tracks: vec![],
            snow_chunks: vec![],
            snow_tracks: vec![],
            liquid01_tracks: vec![],
            actor_tracks: vec![sim_bundle::ActorTrack {
                entity: "Hero".into(),
                frames,
            }],
        };
        data.extend(sim.encode_trailer().map_err(anyhow::Error::msg)?);
        let recipe = Recipe {
            device: Device::Cpu,
            product: Product::Sequence,
            width: 64,
            height: 64,
            samples: 1,
            percentage: 100,
        };
        let index = Index::parse(&data)?.unwrap();
        let manifest = Manifest::from_bytes(&data, recipe)?;
        let descriptor = manifest.encode()?;
        let source = Bundle {
            scene: crate::broker::SceneBacking::Local(Arc::new(data)),
            manifest,
            digest: crate::sha256(&descriptor),
            descriptor,
            view: None,
        ext_tail: None,
        };
        let projected = index.project(&source, &[unit(1), unit(2), unit(4)])?;
        let view = projected.view.as_ref().unwrap();
        let mut wire = Vec::new();
        for i in 0..projected.manifest.chunks.len() {
            wire.extend(view.leaf(source.local_bytes()?, i)?);
        }
        Manifest::decode(&projected.descriptor)?.verify(&wire)?;
        let (parsed, payload_end) = sim_bundle::SimIndex::parse_from_scene(&wire)
            .map_err(anyhow::Error::msg)?
            .unwrap();
        parsed
            .validate_extents(payload_end, true)
            .map_err(anyhow::Error::msg)?;
        let track = &parsed.actor_tracks[0];
        assert_eq!(track.entity, "Hero");
        assert_eq!(track.frames.keys().copied().collect::<Vec<_>>(), vec![1, 2, 4]);
        assert_eq!(track.frames[&1], None);
        assert_eq!(track.frames[&2], track.frames[&4]);
        assert_eq!(&wire[track.frames[&2].clone().unwrap()], b"eval-frame-2");
        assert!(!wire.windows(f3.len()).any(|w| w == f3.as_slice()));
        Ok(())
    }
}
