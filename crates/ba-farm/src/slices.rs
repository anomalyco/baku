//! BAFLUID1 is a sealed blend prefix, shared track indexes, deduplicated
//! sample extents and a JSON footer. Project it *before* offering a lease.
//! No paths are resolved, and no per-worker copy of the large files is made.
use crate::{
    Hash, Unit,
    broker::Bundle,
    manifest::{CHUNK_SIZE, Chunk, Manifest},
};
use anyhow::{Context, Result, ensure};
use ba_protocol::farm::linked;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, ops::Range, sync::Arc};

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

#[derive(Serialize, Deserialize)]
pub(crate) struct Index {
    blend: usize,
    tracks: Vec<Track>,
    #[serde(skip)]
    cold_bytes: u64,
    #[serde(skip)]
    sample_peak: u64,
}

impl Index {
    pub fn parse(bytes: &[u8]) -> Result<Option<Arc<Self>>> {
        let linked = linked::Index::parse(bytes).map_err(anyhow::Error::msg)?;
        let scene = &bytes[..linked.as_ref().map_or(bytes.len(), |i| i.scene_len)];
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

    pub fn project(&self, source: &Bundle, units: &[Unit]) -> Result<Arc<Bundle>> {
        let bytes = source.scene.as_ref().as_ref();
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
            cold_bytes: 0,
            sample_peak: 0,
            blend: self.blend,
            tracks,
        })?;
        ensure!(footer.len() <= MAX_INDEX, "fluid index too large");
        footer.extend_from_slice(&(footer.len() as u32).to_le_bytes());
        footer.extend_from_slice(MAGIC);
        view.footer(footer);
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
        }))
    }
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
    fn footer(&mut self, data: Vec<u8>) {
        self.len += data.len();
        self.parts.extend(
            data.chunks(CHUNK_SIZE as usize)
                .map(|s| Part::Footer(s.to_vec())),
        );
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
                scene: Arc::new(data),
                manifest,
                digest: crate::sha256(&descriptor),
                descriptor,
                view: None,
            };
            assert!(index.project(&source, &[unit(21)]).is_err());
            let projected = index.project(&source, &[unit(9), unit(10)])?;
            let view = projected.view.as_ref().unwrap();
            let mut wire = vec![];
            for i in 0..projected.manifest.chunks.len() {
                wire.extend(view.leaf(source.scene.as_ref().as_ref(), i)?);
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
                view.leaf(source.scene.as_ref().as_ref(), view.parts.len())
                    .is_err()
            );
        }
        Ok(())
    }
}
