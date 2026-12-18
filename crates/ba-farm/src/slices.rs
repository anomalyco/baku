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
}

impl Index {
    pub fn parse(bytes: &[u8]) -> Result<Option<Arc<Self>>> {
        let linked = linked::Index::parse(bytes).map_err(anyhow::Error::msg)?;
        let scene = &bytes[..linked.map_or(bytes.len(), |i| i.scene_len)];
        let Some(body) = scene.strip_suffix(MAGIC) else {
            return Ok(None);
        };
        let end = body.len().checked_sub(4).context("short fluid footer")?;
        let len = u32::from_le_bytes(body[end..].try_into()?) as usize;
        ensure!(len <= MAX_INDEX && len <= end, "invalid fluid index");
        let index: Self = serde_json::from_slice(&body[end - len..end])?;
        ensure!(
            index.blend > 0 && index.blend <= end - len && !index.tracks.is_empty(),
            "invalid blend prefix"
        );
        let mut spans = BTreeMap::new();
        for track in &index.tracks {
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
        Ok(Some(Arc::new(index)))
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
