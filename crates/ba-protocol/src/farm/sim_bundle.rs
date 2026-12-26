//! Packed, versioned, little-endian binary trailer (`BASIM001`) for sealed farm
//! bundles carrying fluid/VDB, `.bsnow` (`BSNOW001` / `BSNOW002` + deduplicated
//! `chunks/*.bchk`), and coupled `BFLUID01` simulation caches.
//!
//! Layout of a sealed scene slice (before any optional `linked` footer):
//! `[0..blend_len)` exact uncompressed `.blend`,
//! `[blend_len..payload_end)` contiguous, non-overlapping, deduplicated extents,
//! `[payload_end..end)` encoded [`SimIndex`],
//! `[end..end+4)` `index_len: u32` (LE),
//! `[end+4..end+12)` [`MAGIC`] (`b"BASIM001"`).

use std::collections::BTreeMap;
use std::ops::Range;

pub const MAGIC: &[u8; 8] = b"BASIM001";
pub const VERSION: u32 = 1;
pub const VERSION_WITH_ACTORS: u32 = 2;
pub const FOOTER_LEN: usize = 12;
pub const SNOW_FLAG_SHOW_POWDER_MESH: u32 = 1;

pub type Span = Range<usize>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum FluidLayer {
    Liquid = 0,
    Spray = 1,
    Wetting = 2,
    ThinFilm = 3,
    ShallowWater = 4,
    Vdb = 5,
}

impl FluidLayer {
    pub fn from_u8(tag: u8) -> Result<Self, String> {
        match tag {
            0 => Ok(Self::Liquid),
            1 => Ok(Self::Spray),
            2 => Ok(Self::Wetting),
            3 => Ok(Self::ThinFilm),
            4 => Ok(Self::ShallowWater),
            5 => Ok(Self::Vdb),
            other => Err(format!("unknown BASIM001 fluid layer tag {other}")),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FluidSample {
    pub number: u32,
    pub data: Option<Span>,
    pub scalars: Option<Span>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FluidTrack {
    pub name: String,
    pub layer: FluidLayer,
    pub index: Option<Span>,
    pub frames: BTreeMap<i32, FluidSample>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnowChunk {
    pub hash: [u8; 32],
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnowSample {
    pub number: u32,
    pub data: Option<Span>,
    /// Sorted, deduplicated indices into [`SimIndex::snow_chunks`].
    pub chunk_refs: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SnowTrack {
    pub index: u32,
    /// Empty for overlay-managed `Snow.{index}.{Surface,Flakes,Powder}`;
    /// non-empty for a single proxy mesh object (`baku_snow_dir` / `baku_snow_path`).
    pub target_object: String,
    pub fps: f32,
    pub show_powder_mesh: bool,
    pub mist_density: f32,
    pub mist_cell: f32,
    pub snow_material: String,
    pub flake_material: String,
    pub powder_material: String,
    pub frames: BTreeMap<i32, SnowSample>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Liquid01Sample {
    pub number: u32,
    pub data: Option<Span>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Liquid01Track {
    pub index: u32,
    pub fps: f32,
    pub body_material: String,
    pub spray_material: String,
    pub pool_material: String,
    pub frames: BTreeMap<i32, Liquid01Sample>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActorTrack {
    pub entity: String,
    /// Per-frame evaluated actor payload (`eval_v3` or `BAAF0001`). `None`
    /// means the saved `.blend` already holds this frame's exact pose.
    pub frames: BTreeMap<i32, Option<Span>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SimIndex {
    pub blend: usize,
    pub fluid_tracks: Vec<FluidTrack>,
    /// Sorted strictly ascending by `hash`.
    pub snow_chunks: Vec<SnowChunk>,
    pub snow_tracks: Vec<SnowTrack>,
    pub liquid01_tracks: Vec<Liquid01Track>,
    pub actor_tracks: Vec<ActorTrack>,
}

impl SimIndex {
    pub fn is_empty(&self) -> bool {
        self.fluid_tracks.is_empty()
            && self.snow_tracks.is_empty()
            && self.liquid01_tracks.is_empty()
            && self.actor_tracks.is_empty()
    }

    /// Encode the canonical `BASIM001` index body (without trailing length + magic).
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        let mut out = Vec::new();
        let version = if self.actor_tracks.is_empty() {
            VERSION
        } else {
            VERSION_WITH_ACTORS
        };
        put_u32(&mut out, version);
        put_u64(&mut out, to_u64(self.blend, "blend length")?);

        put_len(&mut out, self.fluid_tracks.len(), "fluid track count")?;
        for track in &self.fluid_tracks {
            put_str(&mut out, &track.name)?;
            out.push(track.layer as u8);
            put_opt_span(&mut out, track.index.as_ref())?;
            put_len(&mut out, track.frames.len(), "fluid frame count")?;
            for (&frame, sample) in &track.frames {
                out.extend_from_slice(&frame.to_le_bytes());
                put_u32(&mut out, sample.number);
                put_opt_span(&mut out, sample.data.as_ref())?;
                put_opt_span(&mut out, sample.scalars.as_ref())?;
            }
        }

        put_len(&mut out, self.snow_chunks.len(), "snow chunk count")?;
        let mut prev_hash: Option<[u8; 32]> = None;
        for chunk in &self.snow_chunks {
            if prev_hash.is_some_and(|p| p >= chunk.hash) {
                return Err("BASIM001 snow chunks must be strictly sorted by hash".into());
            }
            prev_hash = Some(chunk.hash);
            out.extend_from_slice(&chunk.hash);
            put_span(&mut out, &chunk.span)?;
        }

        put_len(&mut out, self.snow_tracks.len(), "snow track count")?;
        for track in &self.snow_tracks {
            if !track.fps.is_finite() || track.fps < 0.0 {
                return Err("BASIM001 invalid snow fps".into());
            }
            if !track.mist_density.is_finite()
                || track.mist_density < 0.0
                || !track.mist_cell.is_finite()
                || track.mist_cell < 0.0
            {
                return Err("BASIM001 invalid snow mist parameters".into());
            }
            put_u32(&mut out, track.index);
            put_str(&mut out, &track.target_object)?;
            out.extend_from_slice(&track.fps.to_le_bytes());
            let flags = if track.show_powder_mesh {
                SNOW_FLAG_SHOW_POWDER_MESH
            } else {
                0
            };
            put_u32(&mut out, flags);
            out.extend_from_slice(&track.mist_density.to_le_bytes());
            out.extend_from_slice(&track.mist_cell.to_le_bytes());
            put_str(&mut out, &track.snow_material)?;
            put_str(&mut out, &track.flake_material)?;
            put_str(&mut out, &track.powder_material)?;
            put_len(&mut out, track.frames.len(), "snow frame count")?;
            for (&frame, sample) in &track.frames {
                out.extend_from_slice(&frame.to_le_bytes());
                put_u32(&mut out, sample.number);
                put_opt_span(&mut out, sample.data.as_ref())?;
                put_len(&mut out, sample.chunk_refs.len(), "snow chunk ref count")?;
                let mut prev_ref: Option<u32> = None;
                for &idx in &sample.chunk_refs {
                    if prev_ref.is_some_and(|p| p >= idx) {
                        return Err("BASIM001 snow chunk refs must be strictly sorted".into());
                    }
                    if (idx as usize) >= self.snow_chunks.len() {
                        return Err("BASIM001 snow chunk ref out of bounds".into());
                    }
                    prev_ref = Some(idx);
                    put_u32(&mut out, idx);
                }
            }
        }

        put_len(&mut out, self.liquid01_tracks.len(), "liquid01 track count")?;
        for track in &self.liquid01_tracks {
            if !track.fps.is_finite() || track.fps < 0.0 {
                return Err("BASIM001 invalid liquid01 fps".into());
            }
            put_u32(&mut out, track.index);
            out.extend_from_slice(&track.fps.to_le_bytes());
            put_str(&mut out, &track.body_material)?;
            put_str(&mut out, &track.spray_material)?;
            put_str(&mut out, &track.pool_material)?;
            put_len(&mut out, track.frames.len(), "liquid01 frame count")?;
            for (&frame, sample) in &track.frames {
                out.extend_from_slice(&frame.to_le_bytes());
                put_u32(&mut out, sample.number);
                put_opt_span(&mut out, sample.data.as_ref())?;
            }
        }

        if !self.actor_tracks.is_empty() {
            put_len(&mut out, self.actor_tracks.len(), "actor track count")?;
            for track in &self.actor_tracks {
                put_str(&mut out, &track.entity)?;
                put_len(&mut out, track.frames.len(), "actor frame count")?;
                for (&frame, span) in &track.frames {
                    out.extend_from_slice(&frame.to_le_bytes());
                    put_opt_span(&mut out, span.as_ref())?;
                }
            }
        }

        Ok(out)
    }

    /// Encode the index body followed by its 4-byte LE length and 8-byte `BASIM001` magic.
    pub fn encode_trailer(&self) -> Result<Vec<u8>, String> {
        let mut out = self.encode()?;
        let len = u32::try_from(out.len()).map_err(|_| "BASIM001 index exceeds u32")?;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(MAGIC);
        Ok(out)
    }

    /// Parse a `BASIM001` trailer from the end of `scene` (already stripped of any
    /// `linked` suffix). Returns `Ok(None)` when `scene` does not end with [`MAGIC`].
    /// On `Ok(Some((index, payload_end)))`, `payload_end` is the byte offset where
    /// the encoded index starts.
    pub fn parse_from_scene(scene: &[u8]) -> Result<Option<(Self, usize)>, String> {
        let Some(body) = scene.strip_suffix(MAGIC) else {
            return Ok(None);
        };
        let end = body
            .len()
            .checked_sub(4)
            .ok_or("short BASIM001 footer")?;
        let len = u32::from_le_bytes(body[end..].try_into().map_err(|_| "short BASIM001 len")?)
            as usize;
        if len > end {
            return Err("invalid BASIM001 index length".into());
        }
        let payload_end = end - len;
        let index = Self::decode(&body[payload_end..end])?;
        if index.blend > payload_end || index.is_empty() {
            return Err("invalid BASIM001 blend prefix".into());
        }
        index.validate_extents(payload_end, false)?;
        Ok(Some((index, payload_end)))
    }

    /// Decode a canonical `BASIM001` index body, rejecting truncation, unknown
    /// versions/flags, unsorted tables, out-of-range indices, and trailing bytes.
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        let mut r = Reader { bytes, pos: 0 };
        let version = r.u32()?;
        if version != VERSION && version != VERSION_WITH_ACTORS {
            return Err(format!("unsupported BASIM001 version {version}"));
        }
        let blend = to_usize(r.u64()?, "blend length")?;

        let fluid_count = r.count(10, "fluid track")?;
        let mut fluid_tracks = Vec::with_capacity(fluid_count);
        for _ in 0..fluid_count {
            let name = r.str()?;
            let layer = FluidLayer::from_u8(r.u8()?)?;
            let index = r.opt_span()?;
            let frame_count = r.count(10, "fluid frame")?;
            let mut frames = BTreeMap::new();
            let mut prev_frame: Option<i32> = None;
            for _ in 0..frame_count {
                let frame = r.i32()?;
                if prev_frame.is_some_and(|p| p >= frame) {
                    return Err("BASIM001 fluid frames not strictly ascending".into());
                }
                prev_frame = Some(frame);
                let number = r.u32()?;
                let data = r.opt_span()?;
                let scalars = r.opt_span()?;
                frames.insert(
                    frame,
                    FluidSample {
                        number,
                        data,
                        scalars,
                    },
                );
            }
            fluid_tracks.push(FluidTrack {
                name,
                layer,
                index,
                frames,
            });
        }

        let chunk_count = r.count(48, "snow chunk")?;
        let mut snow_chunks = Vec::with_capacity(chunk_count);
        let mut prev_hash: Option<[u8; 32]> = None;
        for _ in 0..chunk_count {
            let hash: [u8; 32] = r
                .take(32)?
                .try_into()
                .map_err(|_| "truncated BASIM001 chunk hash")?;
            if prev_hash.is_some_and(|p| p >= hash) {
                return Err("BASIM001 snow chunks not strictly sorted by hash".into());
            }
            prev_hash = Some(hash);
            let span = r.span()?;
            snow_chunks.push(SnowChunk { hash, span });
        }

        let snow_count = r.count(40, "snow track")?;
        let mut snow_tracks = Vec::with_capacity(snow_count);
        for _ in 0..snow_count {
            let index = r.u32()?;
            let target_object = r.str()?;
            let fps = r.f32()?;
            if !fps.is_finite() || fps < 0.0 {
                return Err("BASIM001 invalid snow fps".into());
            }
            let flags = r.u32()?;
            if flags & !SNOW_FLAG_SHOW_POWDER_MESH != 0 {
                return Err(format!("unknown BASIM001 snow flags {flags}"));
            }
            let mist_density = r.f32()?;
            let mist_cell = r.f32()?;
            if !mist_density.is_finite()
                || mist_density < 0.0
                || !mist_cell.is_finite()
                || mist_cell < 0.0
            {
                return Err("BASIM001 invalid snow mist parameters".into());
            }
            let snow_material = r.str()?;
            let flake_material = r.str()?;
            let powder_material = r.str()?;
            let frame_count = r.count(13, "snow frame")?;
            let mut frames = BTreeMap::new();
            let mut prev_frame: Option<i32> = None;
            for _ in 0..frame_count {
                let frame = r.i32()?;
                if prev_frame.is_some_and(|p| p >= frame) {
                    return Err("BASIM001 snow frames not strictly ascending".into());
                }
                prev_frame = Some(frame);
                let number = r.u32()?;
                let data = r.opt_span()?;
                let ref_count = r.count(4, "snow chunk ref")?;
                let mut chunk_refs = Vec::with_capacity(ref_count);
                let mut prev_ref: Option<u32> = None;
                for _ in 0..ref_count {
                    let idx = r.u32()?;
                    if prev_ref.is_some_and(|p| p >= idx) {
                        return Err("BASIM001 snow chunk refs not strictly sorted".into());
                    }
                    if (idx as usize) >= snow_chunks.len() {
                        return Err("BASIM001 snow chunk ref out of bounds".into());
                    }
                    prev_ref = Some(idx);
                    chunk_refs.push(idx);
                }
                frames.insert(
                    frame,
                    SnowSample {
                        number,
                        data,
                        chunk_refs,
                    },
                );
            }
            snow_tracks.push(SnowTrack {
                index,
                target_object,
                fps,
                show_powder_mesh: flags & SNOW_FLAG_SHOW_POWDER_MESH != 0,
                mist_density,
                mist_cell,
                snow_material,
                flake_material,
                powder_material,
                frames,
            });
        }

        let liq_count = r.count(24, "liquid01 track")?;
        let mut liquid01_tracks = Vec::with_capacity(liq_count);
        for _ in 0..liq_count {
            let index = r.u32()?;
            let fps = r.f32()?;
            if !fps.is_finite() || fps < 0.0 {
                return Err("BASIM001 invalid liquid01 fps".into());
            }
            let body_material = r.str()?;
            let spray_material = r.str()?;
            let pool_material = r.str()?;
            let frame_count = r.count(9, "liquid01 frame")?;
            let mut frames = BTreeMap::new();
            let mut prev_frame: Option<i32> = None;
            for _ in 0..frame_count {
                let frame = r.i32()?;
                if prev_frame.is_some_and(|p| p >= frame) {
                    return Err("BASIM001 liquid01 frames not strictly ascending".into());
                }
                prev_frame = Some(frame);
                let number = r.u32()?;
                let data = r.opt_span()?;
                frames.insert(frame, Liquid01Sample { number, data });
            }
            liquid01_tracks.push(Liquid01Track {
                index,
                fps,
                body_material,
                spray_material,
                pool_material,
                frames,
            });
        }

        let actor_tracks = if version == VERSION_WITH_ACTORS {
            let actor_count = r.count(8, "actor track")?;
            let mut tracks = Vec::with_capacity(actor_count);
            for _ in 0..actor_count {
                let entity = r.str()?;
                let frame_count = r.count(5, "actor frame")?;
                let mut frames = BTreeMap::new();
                let mut prev_frame: Option<i32> = None;
                for _ in 0..frame_count {
                    let frame = r.i32()?;
                    if prev_frame.is_some_and(|p| p >= frame) {
                        return Err("BASIM001 actor frames not strictly ascending".into());
                    }
                    prev_frame = Some(frame);
                    let span = r.opt_span()?;
                    frames.insert(frame, span);
                }
                tracks.push(ActorTrack { entity, frames });
            }
            tracks
        } else {
            Vec::new()
        };

        if r.pos != r.bytes.len() {
            return Err("trailing bytes in BASIM001 index".into());
        }
        Ok(Self {
            blend,
            fluid_tracks,
            snow_chunks,
            snow_tracks,
            liquid01_tracks,
            actor_tracks,
        })
    }

    /// Validate that every referenced span lies within `self.blend..payload_end`
    /// and is non-empty. When `exact_partition` is true, also verify that the
    /// unique spans cover `self.blend..payload_end` with no overlaps or gaps.
    pub fn validate_extents(&self, payload_end: usize, exact_partition: bool) -> Result<(), String> {
        let mut spans: BTreeMap<usize, usize> = BTreeMap::new();
        let mut check = |span: &Span| -> Result<(), String> {
            if !(span.start >= self.blend && span.start < span.end && span.end <= payload_end) {
                return Err("invalid BASIM001 extent".into());
            }
            if exact_partition
                && spans
                    .insert(span.start, span.end)
                    .is_some_and(|old| old != span.end)
            {
                return Err("aliased BASIM001 extent".into());
            }
            Ok(())
        };
        for track in &self.fluid_tracks {
            if let Some(s) = &track.index {
                check(s)?;
            }
            for sample in track.frames.values() {
                if let Some(s) = &sample.data {
                    check(s)?;
                }
                if let Some(s) = &sample.scalars {
                    check(s)?;
                }
            }
        }
        for chunk in &self.snow_chunks {
            check(&chunk.span)?;
        }
        for track in &self.snow_tracks {
            for sample in track.frames.values() {
                if let Some(s) = &sample.data {
                    check(s)?;
                }
            }
        }
        for track in &self.liquid01_tracks {
            for sample in track.frames.values() {
                if let Some(s) = &sample.data {
                    check(s)?;
                }
            }
        }
        for track in &self.actor_tracks {
            for span in track.frames.values().flatten() {
                check(span)?;
            }
        }
        if exact_partition {
            let mut next = self.blend;
            for (start, end) in spans {
                if start != next {
                    return Err("overlap or gap in BASIM001 extents".into());
                }
                next = end;
            }
            if next != payload_end {
                return Err("unindexed BASIM001 payload".into());
            }
        }
        Ok(())
    }

    /// Look up a `BSNOW002` chunk span by its 32-byte BLAKE3 hash via binary search.
    pub fn find_snow_chunk(&self, hash: &[u8; 32]) -> Option<&Span> {
        self.snow_chunks
            .binary_search_by_key(hash, |c| c.hash)
            .ok()
            .map(|i| &self.snow_chunks[i].span)
    }
}

fn to_u64(v: usize, label: &str) -> Result<u64, String> {
    u64::try_from(v).map_err(|_| format!("BASIM001 {label} overflow"))
}

fn to_usize(v: u64, label: &str) -> Result<usize, String> {
    usize::try_from(v).map_err(|_| format!("BASIM001 {label} overflow"))
}

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_len(out: &mut Vec<u8>, len: usize, label: &str) -> Result<(), String> {
    let n = u32::try_from(len).map_err(|_| format!("BASIM001 {label} overflow"))?;
    put_u32(out, n);
    Ok(())
}

fn put_str(out: &mut Vec<u8>, s: &str) -> Result<(), String> {
    put_len(out, s.len(), "string length")?;
    out.extend_from_slice(s.as_bytes());
    Ok(())
}

fn put_span(out: &mut Vec<u8>, span: &Span) -> Result<(), String> {
    if span.start >= span.end {
        return Err("BASIM001 empty or inverted span".into());
    }
    put_u64(out, to_u64(span.start, "span start")?);
    put_u64(out, to_u64(span.end, "span end")?);
    Ok(())
}

fn put_opt_span(out: &mut Vec<u8>, span: Option<&Span>) -> Result<(), String> {
    match span {
        Some(s) => {
            out.push(1);
            put_span(out, s)
        }
        None => {
            out.push(0);
            Ok(())
        }
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or("BASIM001 offset overflow")?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or("truncated BASIM001 index")?;
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn i32(&mut self) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    /// Read a `u32` count and verify the remaining slice can physically hold at
    /// least `count * min_elem_bytes` bytes before allocating.
    fn count(&mut self, min_elem_bytes: usize, label: &str) -> Result<usize, String> {
        let n = usize::try_from(self.u32()?).map_err(|_| format!("BASIM001 {label} overflow"))?;
        let remaining = self.bytes.len() - self.pos;
        let need = n
            .checked_mul(min_elem_bytes)
            .ok_or_else(|| format!("BASIM001 {label} overflow"))?;
        if need > remaining {
            return Err(format!("truncated BASIM001 {label} table"));
        }
        Ok(n)
    }

    fn str(&mut self) -> Result<String, String> {
        let len = self.count(1, "string")?;
        let raw = self.take(len)?;
        std::str::from_utf8(raw)
            .map(str::to_owned)
            .map_err(|_| "invalid UTF-8 in BASIM001 string".into())
    }

    fn span(&mut self) -> Result<Span, String> {
        let start = to_usize(self.u64()?, "span start")?;
        let end = to_usize(self.u64()?, "span end")?;
        if start >= end {
            return Err("BASIM001 empty or inverted span".into());
        }
        Ok(start..end)
    }

    fn opt_span(&mut self) -> Result<Option<Span>, String> {
        match self.u8()? {
            0 => Ok(None),
            1 => self.span().map(Some),
            tag => Err(format!("invalid BASIM001 optional span tag {tag}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_reject_corrupt() {
        let mut snow_frames = BTreeMap::new();
        snow_frames.insert(
            1,
            SnowSample {
                number: 1,
                data: Some(20..30),
                chunk_refs: vec![0, 1],
            },
        );
        let mut liq_frames = BTreeMap::new();
        liq_frames.insert(
            1,
            Liquid01Sample {
                number: 1,
                data: Some(30..40),
            },
        );
        let idx = SimIndex {
            blend: 10,
            fluid_tracks: vec![],
            snow_chunks: vec![
                SnowChunk {
                    hash: [1; 32],
                    span: 10..15,
                },
                SnowChunk {
                    hash: [2; 32],
                    span: 15..20,
                },
            ],
            snow_tracks: vec![SnowTrack {
                index: 0,
                target_object: String::new(),
                fps: 24.0,
                show_powder_mesh: true,
                mist_density: 0.5,
                mist_cell: 0.1,
                snow_material: "Snow.Look".into(),
                flake_material: "Snow.Flake".into(),
                powder_material: "Snow.Flake".into(),
                frames: snow_frames,
            }],
            liquid01_tracks: vec![Liquid01Track {
                index: 0,
                fps: 24.0,
                body_material: "Liquid.0.Body".into(),
                spray_material: "Liquid.0.Spray".into(),
                pool_material: "Liquid.0.Pool".into(),
                frames: liq_frames,
            }],
            actor_tracks: vec![],
        };
        let mut scene = vec![0u8; 40];
        scene.extend(idx.encode_trailer().unwrap());
        let (parsed, payload_end) = SimIndex::parse_from_scene(&scene).unwrap().unwrap();
        assert_eq!(payload_end, 40);
        assert_eq!(parsed, idx);
        parsed.validate_extents(payload_end, true).unwrap();
        assert_eq!(parsed.find_snow_chunk(&[2; 32]), Some(&(15..20)));
        assert_eq!(parsed.find_snow_chunk(&[9; 32]), None);

        // Trailing byte rejected.
        let mut body = idx.encode().unwrap();
        body.push(0);
        assert!(SimIndex::decode(&body).is_err());

        // Hostile count rejected without allocating.
        let mut bad = Vec::new();
        bad.extend_from_slice(&VERSION.to_le_bytes());
        bad.extend_from_slice(&0u64.to_le_bytes());
        bad.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(SimIndex::decode(&bad).is_err());
    }

    #[test]
    fn actor_tracks_roundtrip_as_v2_and_validate_extents() {
        let mut frames = BTreeMap::new();
        frames.insert(1, None);
        frames.insert(2, Some(10..24));
        frames.insert(3, Some(10..24)); // deduplicated pose
        let idx = SimIndex {
            blend: 10,
            fluid_tracks: vec![],
            snow_chunks: vec![],
            snow_tracks: vec![],
            liquid01_tracks: vec![],
            actor_tracks: vec![ActorTrack {
                entity: "Hero".into(),
                frames,
            }],
        };
        let mut scene = vec![0u8; 24];
        scene.extend(idx.encode_trailer().unwrap());
        let (parsed, payload_end) = SimIndex::parse_from_scene(&scene).unwrap().unwrap();
        assert_eq!(payload_end, 24);
        assert_eq!(parsed, idx);
        parsed.validate_extents(payload_end, true).unwrap();
    }
}