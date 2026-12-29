//! Canonical, bounded descriptors for exact farm payloads.
//!
//! A [`Manifest`] freezes one exact byte string - a scene with its optional
//! indexed Baku Fluid/OpenVDB payload or a returned
//! PNG - into leaves with a short tail per file. Every chunk carries both hashes the farm
//! contract needs: SHA-256 for the release-grade identity and BLAKE3 for the
//! content-addressed store key. The encoded descriptor is the root of the
//! transfer: workers ask for exactly the chunks it lists and home rehashes the
//! assembled bytes before it opens or publishes anything.
//!
//! Encoding is canonical and bounded: one version byte followed by a postcard
//! body in this fixed field order (`chunks`, `len`, `sha256`, `recipe`).
//! [`Manifest::decode`] rejects unknown versions, trailing or otherwise
//! non-canonical bytes, more than [`MAX_CHUNKS`] chunks, chunk sizes outside
//! `1..=CHUNK_SIZE`, short non-final chunks in v1, a length that disagrees with the
//! chunk list, an unrenderable recipe and descriptors over
//! [`MAX_DESCRIPTOR`] bytes.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use crate::{Hash, Recipe, sha256};

/// Largest leaf. Small exact saves use finer boundaries so relocating a
/// pointer does not also invalidate all unchanged scene data.
pub const CHUNK_SIZE: u32 = crate::wire::MAX_BULK_LEAF;
const SMALL: u32 = 32 * 1024;
/// Preserve existing content addresses for every previously supported scene.
const TARGET_LEAVES: u64 = 512;

fn stride(len: u64) -> u32 {
    let mut size = SMALL;
    while size < CHUNK_SIZE && len > u64::from(size) * TARGET_LEAVES {
        size *= 2;
    }
    size
}

/// Keep the v1 stride for existing payloads, then grow the leaf table
/// once the largest wire leaf is reached.
const MAX_FIXED_CHUNKS: usize = (MAX_DATA / CHUNK_SIZE as u64) as usize;
// Leave space for independent fluid sample tails even at the linked file
// limit. 68 bytes per maximal encoded leaf plus fixed descriptor fields.
pub(crate) const MAX_TAILS: usize = ba_protocol::farm::linked::MAX_FILES + 4096;
const _: () = assert!(MAX_CHUNKS * 68 + 256 <= MAX_DESCRIPTOR);
pub const MAX_CHUNKS: usize = MAX_FIXED_CHUNKS + MAX_TAILS;

/// Maximum described byte string.
pub const MAX_DATA: u64 = ba_protocol::farm::MAX_SCENE_BYTES;

/// Maximum canonical descriptor size.
pub const MAX_DESCRIPTOR: usize = 2 << 20;

/// Bumped whenever the descriptor layout or chunking rule changes.
const VERSION: u8 = 1;
const FILE_LEAVES: u8 = 2;
const SLICED: u8 = 3;
// v4: required OCIO tree digest followed by the unchanged postcard body.
// The schema and live protocol version are fixed by the negotiated ALPN.
const BSG1: u8 = 4;

/// Domain separation for [`Manifest::recipe_hash`].
const RECIPE_DOMAIN: &[u8] = b"baku/recipe/1";

fn blake3_of(data: &[u8]) -> Hash {
    *blake3::hash(data).as_bytes()
}

fn take_bundle_slice<'a>(data: &'a [u8], cursor: &mut usize, n: usize) -> Result<&'a [u8]> {
    let end = cursor
        .checked_add(n)
        .context("BRRB0001 bundle offset overflow")?;
    let slice = data
        .get(*cursor..end)
        .context("truncated BRRB0001 input bundle")?;
    *cursor = end;
    Ok(slice)
}

fn read_bundle_u32(data: &[u8], cursor: &mut usize) -> Result<u32> {
    let bytes: [u8; 4] = take_bundle_slice(data, cursor, 4)?
        .try_into()
        .context("invalid BRRB0001 u32 field")?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_bundle_u64(data: &[u8], cursor: &mut usize) -> Result<u64> {
    let bytes: [u8; 8] = take_bundle_slice(data, cursor, 8)?
        .try_into()
        .context("invalid BRRB0001 u64 field")?;
    Ok(u64::from_le_bytes(bytes))
}

/// One ordered leaf of a manifest: its length and both digests.
#[derive(Clone, Copy, Debug, PartialEq, Eq, std::hash::Hash, Serialize, Deserialize)]
pub struct Chunk {
    /// Byte length of this chunk.
    pub len: u32,
    /// SHA-256 of the chunk bytes.
    pub sha256: Hash,
    /// BLAKE3 of the chunk bytes, also the content-addressed store key.
    pub blake3: Hash,
}

impl Chunk {
    /// Describe one chunk of data.
    pub fn new(data: &[u8]) -> Self {
        let len = u32::try_from(data.len()).unwrap_or(u32::MAX);
        Self {
            len,
            sha256: sha256(data),
            blake3: blake3_of(data),
        }
    }

    /// Check length and both digests against exactly these bytes.
    pub fn check(&self, data: &[u8]) -> Result<()> {
        if self.len == 0 || self.len > CHUNK_SIZE {
            bail!("chunk length {} outside 1..={CHUNK_SIZE}", self.len);
        }
        if data.len() != self.len as usize {
            bail!(
                "chunk declares {} bytes but carries {}",
                self.len,
                data.len()
            );
        }
        if sha256(data) != self.sha256 {
            bail!("chunk sha256 mismatch");
        }
        if blake3_of(data) != self.blake3 {
            bail!("chunk blake3 mismatch");
        }
        Ok(())
    }
}

/// Exact bytes of one immutable payload plus the recipe they render.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Manifest {
    /// Ordered chunks; v2 restarts chunking at every file boundary.
    pub chunks: Vec<Chunk>,
    /// Derived only after validating the bounded table. Never on the wire.
    #[serde(skip)]
    offsets: Option<Vec<usize>>,
    #[serde(skip)]
    sliced: bool,
    #[serde(skip)]
    ocio: Option<Hash>,
    /// Total assembled length in bytes.
    pub len: u64,
    /// SHA-256 of the assembled bytes.
    pub sha256: Hash,
    /// Effective render recipe this payload belongs to.
    pub recipe: Recipe,
}

impl Manifest {
    /// Some only for a negotiated native snapshot, never for PNGs or legacy saves.
    pub fn bsg1_ocio(&self) -> Option<Hash> {
        self.ocio
    }

    /// Describe an evaluated snapshot produced by [crate::bsg::pack].
    pub fn from_bsg1(data: &[u8], recipe: Recipe, ocio: Hash) -> Result<Self> {
        anyhow::ensure!(ocio != [0; 32], "missing OCIO identity");
        let mut m = Self {
            chunks: crate::bsg::chunks(data)?,
            len: data.len() as u64,
            sha256: sha256(data),
            recipe,
            offsets: Some(vec![]),
            sliced: true,
            ocio: Some(ocio),
        };
        m.structure()?;
        m.index();
        Ok(m)
    }

    pub(crate) fn file_leaves(&self) -> bool {
        self.offsets.is_some() && !self.sliced
    }

    /// The launcher's extraction decision must agree with the disk quota
    /// charged at admission, even when the suffix straddles two leaves.
    pub(crate) fn verify_framing(&self, tail: &[u8]) -> Result<()> {
        if self.ocio.is_none()
            && self.file_leaves() != tail.ends_with(ba_protocol::farm::linked::MAGIC)
        {
            bail!("linked scene framing disagrees with manifest");
        }
        Ok(())
    }
    pub(crate) fn projected(
        chunks: Vec<Chunk>,
        len: u64,
        sha256: Hash,
        recipe: Recipe,
        linked: bool,
    ) -> Result<Self> {
        let mut m = Self {
            chunks,
            len,
            sha256,
            recipe,
            offsets: Some(vec![]),
            sliced: !linked,
            ocio: None,
        };
        m.structure()?;
        m.index();
        Ok(m)
    }

    /// Freeze returned output image bytes using maximal `CHUNK_SIZE` (4 MiB)
    /// leaves so a 3–4 MiB PNG crosses the wire in one leaf instead of ~100
    /// 32 KiB leaves. Uses canonical `SLICED` framing already accepted by
    /// [`Manifest::decode`] and [`Manifest::verify`].
    pub fn from_output_bytes(data: &[u8], recipe: Recipe) -> Result<Self> {
        if data.is_empty() {
            bail!("cannot describe an empty payload");
        }
        if data.len() as u64 > MAX_DATA {
            bail!("payload is {} bytes (max {MAX_DATA})", data.len());
        }
        if recipe.dimensions().is_none() {
            bail!("recipe is not renderable");
        }
        let chunks: Vec<Chunk> = data.chunks(CHUNK_SIZE as usize).map(Chunk::new).collect();
        let digest = if chunks.len() == 1 {
            chunks[0].sha256
        } else {
            sha256(data)
        };
        Self::projected(chunks, data.len() as u64, digest, recipe, false)
    }

    /// Freeze a `BRRB0001` remote-run input bundle (or fall back to
    /// [`Manifest::from_output_bytes`] for non-bundle bytes) while keeping
    /// every input file's first leaf independently aligned.
    pub fn from_input_bundle_bytes(data: &[u8], recipe: Recipe) -> Result<Self> {
        use ba_protocol::farm::remote_run::{BUNDLE_MAGIC, BUNDLE_VERSION};
        if data.is_empty() {
            bail!("cannot describe an empty payload");
        }
        if data.len() as u64 > MAX_DATA {
            bail!("payload is {} bytes (max {MAX_DATA})", data.len());
        }
        if recipe.dimensions().is_none() {
            bail!("recipe is not renderable");
        }
        if !data.starts_with(BUNDLE_MAGIC) {
            return Self::from_output_bytes(data, recipe);
        }

        let mut cursor = 0usize;
        let magic = take_bundle_slice(data, &mut cursor, BUNDLE_MAGIC.len())?;
        anyhow::ensure!(magic == &BUNDLE_MAGIC[..], "invalid BRRB0001 magic");
        let version = read_bundle_u32(data, &mut cursor)?;
        anyhow::ensure!(
            version == BUNDLE_VERSION,
            "unsupported BRRB0001 bundle version {version}"
        );
        let spec_len = usize::try_from(read_bundle_u32(data, &mut cursor)?)
            .context("BRRB0001 spec length overflow")?;
        let _spec = take_bundle_slice(data, &mut cursor, spec_len)?;
        let file_count = usize::try_from(read_bundle_u32(data, &mut cursor)?)
            .context("BRRB0001 file count overflow")?;
        let header_end = cursor;
        let header = &data[..header_end];

        let mut entries = Vec::new();
        for _ in 0..file_count {
            let entry_start = cursor;
            let rel_len = usize::try_from(read_bundle_u32(data, &mut cursor)?)
                .context("BRRB0001 path length overflow")?;
            let _rel = take_bundle_slice(data, &mut cursor, rel_len)?;
            let file_len = usize::try_from(read_bundle_u64(data, &mut cursor)?)
                .context("BRRB0001 file length overflow")?;
            let _digest = take_bundle_slice(data, &mut cursor, 32)?;
            let payload_start = cursor;
            let _file = take_bundle_slice(data, &mut cursor, file_len)?;
            entries.push((entry_start, payload_start, cursor));
        }
        anyhow::ensure!(
            cursor == data.len(),
            "trailing or truncated bytes in BRRB0001 input bundle"
        );

        let chunk_size = CHUNK_SIZE as usize;
        let mut chunks = Vec::new();
        let push_range = |chunks: &mut Vec<Chunk>, start: usize, end: usize| {
            for part in data[start..end].chunks(chunk_size) {
                chunks.push(Chunk::new(part));
            }
        };
        for part in header.chunks(chunk_size) {
            chunks.push(Chunk::new(part));
        }
        let aligned_count = entries
            .iter()
            .filter(|&&(_, payload_start, end)| end - payload_start >= chunk_size)
            .count();
        let coalesce_small = 1usize
            .saturating_add(file_count)
            .saturating_add(aligned_count)
            > MAX_TAILS;
        if !coalesce_small {
            for &(start, payload_start, end) in &entries {
                if end - payload_start >= chunk_size {
                    // Keep multi-chunk file payloads aligned at byte 0 of their
                    // own 4 MiB leaves so duplicate blocks deduplicate cleanly.
                    push_range(&mut chunks, start, payload_start);
                    push_range(&mut chunks, payload_start, end);
                } else {
                    push_range(&mut chunks, start, end);
                }
            }
        } else {
            const SMALL_ENTRY: usize = 64 * 1024;
            let mut pending: Option<(usize, usize)> = None;
            for (start, payload_start, end) in entries {
                let len = end - start;
                if end - payload_start >= chunk_size {
                    // Coalesce the contiguous entry header with any pending
                    // small entries so the payload still begins on a chunk boundary.
                    let hdr_start = pending.take().map_or(start, |(ps, _)| ps);
                    push_range(&mut chunks, hdr_start, payload_start);
                    push_range(&mut chunks, payload_start, end);
                } else if len >= SMALL_ENTRY {
                    if let Some((pending_start, pending_end)) = pending.take() {
                        push_range(&mut chunks, pending_start, pending_end);
                    }
                    push_range(&mut chunks, start, end);
                } else {
                    match pending {
                        Some((pending_start, pending_end))
                            if pending_end - pending_start + len > chunk_size =>
                        {
                            push_range(&mut chunks, pending_start, pending_end);
                            pending = Some((start, end));
                        }
                        Some((pending_start, _)) => {
                            pending = Some((pending_start, end));
                        }
                        None => pending = Some((start, end)),
                    }
                }
            }
            if let Some((pending_start, pending_end)) = pending {
                push_range(&mut chunks, pending_start, pending_end);
            }
        }
        let digest = if chunks.len() == 1 {
            chunks[0].sha256
        } else {
            sha256(data)
        };
        Self::projected(chunks, data.len() as u64, digest, recipe, false)
    }

    /// Freeze exactly these bytes for this recipe.
    pub fn from_bytes(data: &[u8], recipe: Recipe) -> Result<Self> {
        if data.is_empty() {
            bail!("cannot describe an empty payload");
        }
        if data.len() as u64 > MAX_DATA {
            bail!("payload is {} bytes (max {MAX_DATA})", data.len());
        }
        if recipe.dimensions().is_none() {
            bail!("recipe is not renderable");
        }
        let linked = ba_protocol::farm::linked::Index::parse(data).map_err(anyhow::Error::msg)?;
        let mut chunks = vec![];
        if let Some(index) = &linked {
            // An identical master (including its final short leaf) must produce
            // identical store keys regardless of shot size or preceding files.
            let mut rest = data;
            for (_, len) in index.entries() {
                let (file, tail) = rest.split_at(len);
                chunks.extend(file.chunks(CHUNK_SIZE as usize).map(Chunk::new));
                rest = tail;
            }
            chunks.push(Chunk::new(rest));
        } else {
            chunks.extend(
                data.chunks(stride(data.len() as u64) as usize)
                    .map(Chunk::new),
            );
        }
        let mut manifest = Self {
            sliced: false,
            ocio: None,
            offsets: linked.map(|_| vec![]),
            chunks,
            len: data.len() as u64,
            sha256: sha256(data),
            recipe,
        };
        manifest.structure()?;
        manifest.index();
        Ok(manifest)
    }

    fn index(&mut self) {
        if let Some(offsets) = &mut self.offsets {
            let mut start = 0;
            for chunk in &self.chunks {
                offsets.push(start);
                start += chunk.len as usize;
            }
        }
    }

    /// Encode the canonical bounded descriptor.
    pub fn encode(&self) -> Result<Vec<u8>> {
        self.structure()?;
        let body = postcard::to_allocvec(self).context("encode manifest")?;
        let size = body
            .len()
            .checked_add(if self.ocio.is_some() { 33 } else { 1 })
            .context("manifest size overflow")?;
        if size > MAX_DESCRIPTOR {
            bail!("manifest descriptor is {size} bytes (max {MAX_DESCRIPTOR})");
        }
        let mut out = Vec::with_capacity(size);
        if let Some(ocio) = self.ocio {
            out.push(BSG1);
            out.extend_from_slice(&ocio);
        } else {
            out.push(if self.sliced {
                SLICED
            } else if self.file_leaves() {
                FILE_LEAVES
            } else {
                VERSION
            });
        }
        out.extend_from_slice(&body);
        Ok(out)
    }

    /// Decode a canonical bounded descriptor.
    ///
    /// Re-encoding the parsed value must reproduce the input byte for byte, so
    /// overlong varints, trailing bytes and any other non-canonical spelling
    /// are refused.
    pub fn decode(data: &[u8]) -> Result<Self> {
        if data.len() > MAX_DESCRIPTOR {
            bail!(
                "manifest descriptor is {} bytes (max {MAX_DESCRIPTOR})",
                data.len()
            );
        }
        let Some((version, body)) = data.split_first() else {
            bail!("empty manifest descriptor");
        };
        if !matches!(*version, VERSION | FILE_LEAVES | SLICED | BSG1) {
            bail!("unsupported manifest version {version}");
        }
        let (ocio, body) = if *version == BSG1 {
            let (hash, body) = body
                .split_first_chunk::<32>()
                .context("missing OCIO digest")?;
            anyhow::ensure!(*hash != [0; 32], "missing OCIO identity");
            (Some(*hash), body)
        } else {
            (None, body)
        };
        let (count, _) = postcard::take_from_bytes::<u32>(body)?;
        if !(1..=MAX_CHUNKS as u32).contains(&count) {
            bail!("invalid descriptor chunk count");
        }
        let mut manifest: Self = postcard::from_bytes(body).context("decode manifest")?;
        if *version != VERSION {
            manifest.ocio = ocio;
            manifest.sliced = matches!(*version, SLICED | BSG1);
            manifest.offsets = Some(vec![]);
        }
        manifest.structure()?;
        manifest.index();
        if manifest.encode()?.as_slice() != data {
            bail!("manifest descriptor is not canonical");
        }
        Ok(manifest)
    }

    /// Stable hash of the effective recipe.
    ///
    /// A recipe is a fixed-size record of integers and enums, so encoding it
    /// cannot fail short of allocation failure.
    pub fn recipe_hash(&self) -> Hash {
        let body = postcard::to_allocvec(&self.recipe).expect("fixed-size recipe encoding");
        let mut buffer = Vec::with_capacity(RECIPE_DOMAIN.len() + body.len());
        buffer.extend_from_slice(RECIPE_DOMAIN);
        buffer.extend_from_slice(&body);
        sha256(&buffer)
    }

    /// Borrow chunk `index` (0-based) out of the assembled bytes.
    ///
    /// The returned slice is bound to `data`; this only slices and never
    /// rehashes, so callers that need integrity use [`Manifest::verify`] or
    /// [`Chunk::check`].
    pub fn chunk<'a>(&self, index: u32, data: &'a [u8]) -> Result<&'a [u8]> {
        self.structure()?;
        self.validated_chunk(index, data)
    }

    // The broker owns an immutable manifest validated at construction.
    // Do not rescan every leaf for every request (quadratic on large scenes).
    pub(crate) fn validated_chunk<'a>(&self, index: u32, data: &'a [u8]) -> Result<&'a [u8]> {
        anyhow::ensure!(data.len() as u64 == self.len, "manifest length mismatch");
        self.validated_prefix_chunk(index, data)
    }

    pub(crate) fn validated_prefix_chunk<'a>(&self, index: u32, data: &'a [u8]) -> Result<&'a [u8]> {
        let (start, end) = self.bounds(index)?;
        data.get(start..end)
            .with_context(|| format!("chunk {index} slice is out of range"))
    }

    /// Validate the assembled bytes end to end.
    pub fn verify(&self, data: &[u8]) -> Result<()> {
        self.structure()?;
        self.verify_framing(data)?;
        if data.len() as u64 != self.len {
            bail!(
                "data is {} bytes but the manifest declares {}",
                data.len(),
                self.len
            );
        }
        if sha256(data) != self.sha256 {
            bail!("payload sha256 does not match the manifest");
        }
        if self.ocio.is_some() {
            anyhow::ensure!(
                crate::bsg::chunks(data)? == self.chunks,
                "invalid BSG1 boundaries"
            );
            return Ok(());
        }
        for (index, chunk) in self.chunks.iter().enumerate() {
            let (start, end) = self.bounds(index as u32)?;
            let slice = data
                .get(start..end)
                .with_context(|| format!("chunk {index} slice is out of range"))?;
            chunk
                .check(slice)
                .with_context(|| format!("chunk {index}"))?;
        }
        Ok(())
    }

    fn structure(&self) -> Result<()> {
        if self.file_leaves() && self.chunks.len() < 3 {
            bail!("missing linked scene, asset or index");
        }
        if self.chunks.is_empty() {
            bail!("manifest has no chunks");
        }
        if self.len > MAX_DATA
            || self.chunks.len() > MAX_CHUNKS
            || (self.offsets.is_none() && self.chunks.len() > MAX_FIXED_CHUNKS)
        {
            bail!(
                "manifest has {} chunks (max {MAX_CHUNKS})",
                self.chunks.len()
            );
        }
        self.recipe
            .dimensions()
            .context("manifest recipe is not renderable")?;
        if self.ocio.is_some() {
            anyhow::ensure!(
                self.recipe.product == crate::Product::Sequence,
                "BSG1 manifest exceeds live worker limits"
            );
        }
        let mut total: u64 = 0;
        let mut tails = 0;
        let stride = if self.offsets.is_some() {
            CHUNK_SIZE
        } else {
            stride(self.len)
        };
        for (index, chunk) in self.chunks.iter().enumerate() {
            if chunk.len == 0 || chunk.len > stride {
                bail!(
                    "chunk {index} length {} outside 1..={CHUNK_SIZE}",
                    chunk.len
                );
            }
            if self.offsets.is_none() && index + 1 < self.chunks.len() && chunk.len != stride {
                bail!("chunk {index} is short before the final chunk");
            }
            if self.ocio.is_none() && self.offsets.is_some() && chunk.len < CHUNK_SIZE {
                tails += 1;
                if tails > MAX_TAILS {
                    bail!("too many short file leaves");
                }
            }
            total = total
                .checked_add(u64::from(chunk.len))
                .context("manifest length overflow")?;
        }
        if total != self.len {
            bail!(
                "manifest length {} disagrees with chunk total {total}",
                self.len
            );
        }
        Ok(())
    }

    fn bounds(&self, index: u32) -> Result<(usize, usize)> {
        let offset = index as usize;
        let chunk = self.chunks.get(offset).with_context(|| {
            format!(
                "chunk index {index} out of range for {} chunks",
                self.chunks.len()
            )
        })?;
        let start = match &self.offsets {
            Some(offsets) => *offsets.get(offset).context("missing chunk offset")?,
            None => offset
                .checked_mul(stride(self.len) as usize)
                .context("chunk offset overflow")?,
        };
        let end = start
            .checked_add(chunk.len as usize)
            .context("chunk end overflow")?;
        Ok((start, end))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Device, Product};

    fn recipe(samples: u32) -> Recipe {
        Recipe {
            product: Product::Sequence,
            device: Device::Cpu,
            width: 640,
            height: 360,
            percentage: 100,
            samples,
        }
    }

    fn payload(len: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        let mut state = 0x1234_5678u32;
        while out.len() < len {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            out.extend_from_slice(&state.to_le_bytes());
        }
        out.truncate(len);
        out
    }

    #[test]
    fn chunk_hashes_and_check() {
        let data = b"packed scene";
        let chunk = Chunk::new(data);
        assert_eq!(chunk.len, data.len() as u32);
        assert_eq!(chunk.sha256, sha256(data));
        assert_eq!(chunk.blake3, blake3_of(data));
        chunk.check(data).expect("matching chunk");
        assert!(chunk.check(b"packed scena").is_err());
        assert!(chunk.check(b"short").is_err());
    }

    #[test]
    fn chunk_check_bounds() {
        let empty = Chunk::new(b"");
        assert!(empty.check(b"").is_err());
        let too_big = Chunk::new(&vec![0u8; CHUNK_SIZE as usize + 1]);
        assert!(too_big.check(&vec![0u8; CHUNK_SIZE as usize + 1]).is_err());
    }

    #[test]
    fn roundtrip_is_canonical() {
        let data = payload(SMALL as usize * 2 + 17);
        let manifest = Manifest::from_bytes(&data, recipe(8)).expect("manifest");
        assert_eq!(manifest.chunks.len(), 3);
        assert_eq!(manifest.chunks[0].len, SMALL);
        assert_eq!(manifest.chunks[1].len, SMALL);
        assert_eq!(manifest.chunks[2].len, 17);
        let encoded = manifest.encode().expect("encode");
        assert!(encoded.len() <= MAX_DESCRIPTOR);
        assert_eq!(encoded[0], VERSION);
        let decoded = Manifest::decode(&encoded).expect("decode");
        assert_eq!(decoded.len, manifest.len);
        assert_eq!(decoded.sha256, manifest.sha256);
        assert_eq!(decoded.chunks.len(), manifest.chunks.len());
        assert_eq!(decoded.recipe, manifest.recipe);
        assert_eq!(decoded.encode().expect("re-encode"), encoded);
        decoded.verify(&data).expect("verify");
    }

    #[test]
    fn linked_master_keeps_its_full_leaves_and_tail_after_a_shot_changes() {
        use ba_protocol::farm::linked::Index;
        let master = payload(CHUNK_SIZE as usize + 47);
        let seal = |len: usize| {
            let mut data = payload(len);
            data.extend_from_slice(&master);
            let index = Index {
                scene: "shots/s01/main.blend".into(),
                scene_len: len,
                files: vec![("assets/hero.blend".into(), master.len())],
            };
            data.extend(index.footer(data.len()).unwrap());
            let encoded = Manifest::from_bytes(&data, recipe(4))
                .unwrap()
                .encode()
                .unwrap();
            let m = Manifest::decode(&encoded).unwrap();
            m.verify(&data).unwrap();
            assert_eq!(m.chunk(2, &data).unwrap(), &master[CHUNK_SIZE as usize..]);
            m
        };
        let first = seal(17);
        let second = seal(170_997);
        assert_ne!(first.chunks[0], second.chunks[0]);
        assert_eq!(first.chunks[1..3], second.chunks[1..3]);
    }

    #[test]
    fn decode_rejects_bad_descriptors() {
        let data = payload(64 * 1024);
        let manifest = Manifest::from_bytes(&data, recipe(16)).expect("manifest");
        let encoded = manifest.encode().expect("encode");

        let mut trailing = encoded.clone();
        trailing.push(0);
        assert!(Manifest::decode(&trailing).is_err());

        assert!(Manifest::decode(&encoded[..encoded.len() - 1]).is_err());
        assert!(Manifest::decode(b"").is_err());

        let mut wrong_version = encoded.clone();
        wrong_version[0] = BSG1 + 1;
        assert!(Manifest::decode(&wrong_version).is_err());

        assert!(Manifest::decode(&vec![0u8; MAX_DESCRIPTOR + 1]).is_err());

        // A body that parses but disagrees with its own chunk list.
        let mut broken = manifest.clone();
        broken.len += 1;
        let mut body = vec![VERSION];
        body.extend_from_slice(&postcard::to_allocvec(&broken).expect("body"));
        assert!(Manifest::decode(&body).is_err());
    }

    #[test]
    fn decode_rejects_non_canonical_varint() {
        let data = payload(32);
        let manifest = Manifest::from_bytes(&data, recipe(4)).expect("manifest");
        let encoded = manifest.encode().expect("encode");
        // The version byte is followed by the chunk-count varint. Spell the
        // same count as an overlong two-byte varint.
        let count = manifest.chunks.len();
        assert_eq!(count, 1);
        assert_eq!(encoded[1], 1);
        let mut overlong = Vec::with_capacity(encoded.len() + 1);
        overlong.push(encoded[0]);
        overlong.push(0x81);
        overlong.push(0x00);
        overlong.extend_from_slice(&encoded[2..]);
        assert!(Manifest::decode(&overlong).is_err());
    }

    #[test]
    fn verify_catches_tampering() {
        let data = payload(CHUNK_SIZE as usize + 5);
        let manifest = Manifest::from_bytes(&data, recipe(32)).expect("manifest");
        let mut tampered = data.clone();
        tampered[CHUNK_SIZE as usize + 1] ^= 0xff;
        assert!(manifest.verify(&tampered).is_err());
        assert!(manifest.verify(&data[..data.len() - 1]).is_err());
        assert!(manifest.verify(&data).is_ok());

        let mut chunk_tampered = manifest.clone();
        chunk_tampered.chunks[0].sha256[0] ^= 0xff;
        assert!(chunk_tampered.verify(&data).is_err());

        let mut order_tampered = manifest.clone();
        order_tampered.chunks.swap(0, 1);
        assert!(order_tampered.verify(&data).is_err());
    }

    #[test]
    fn chunk_slices_are_bounded() {
        let data = payload(SMALL as usize + 3);
        let manifest = Manifest::from_bytes(&data, recipe(2)).expect("manifest");
        assert_eq!(
            manifest.chunk(0, &data).expect("first").len(),
            SMALL as usize
        );
        assert_eq!(
            manifest.chunk(1, &data).expect("second"),
            &data[SMALL as usize..]
        );
        assert!(manifest.chunk(2, &data).is_err());
        assert!(manifest.chunk(0, &data[..10]).is_err());
    }

    #[test]
    fn recipe_hash_is_stable() {
        let data = payload(1024);
        let manifest = Manifest::from_bytes(&data, recipe(8)).expect("manifest");
        let hash = manifest.recipe_hash();
        assert_eq!(hash, manifest.recipe_hash());
        let decoded = Manifest::decode(&manifest.encode().expect("encode")).expect("decode");
        assert_eq!(decoded.recipe_hash(), hash);
        let other = Manifest::from_bytes(&data, recipe(9)).expect("other");
        assert_ne!(other.recipe_hash(), hash);
    }

    #[test]
    fn from_bytes_rejects_bad_input() {
        assert!(Manifest::from_bytes(b"", recipe(8)).is_err());
        let bad_recipe = Recipe {
            product: Product::Sequence,
            device: Device::Cpu,
            width: 0,
            height: 360,
            percentage: 100,
            samples: 8,
        };
        assert!(Manifest::from_bytes(b"abc", bad_recipe).is_err());
    }

    #[test]
    fn production_sizes_roundtrip_without_allocating_the_scene() {
        for len in [601 << 20, 2_801_826_229, 8 << 30, (16 << 30) + 1, 32 << 30] {
            let size = stride(len) as u64;
            let chunks = (0..len.div_ceil(size))
                .map(|i| Chunk {
                    len: size.min(len - i * size) as u32,
                    sha256: [1; 32],
                    blake3: [2; 32],
                })
                .collect();
            let manifest = Manifest {
                sliced: false,
                ocio: None,
                offsets: None,
                chunks,
                len,
                sha256: [3; 32],
                recipe: recipe(4),
            };
            let encoded = manifest.encode().unwrap();
            assert!(encoded.len() <= crate::wire::MAX_BULK_NODE as usize);
            let decoded = Manifest::decode(&encoded).unwrap();
            assert_eq!(
                decoded.bounds(decoded.chunks.len() as u32 - 1).unwrap().1 as u64,
                len
            );
            assert!(
                crate::worker::capacity(
                    len,
                    None,
                    100 << 30,
                    0,
                    crate::store::disk_budget(None, 100 << 30, 0),
                )
                    .is_none()
            );
            assert!(crate::transfer::staging_ms(len) > 120_000);
        }
    }

    #[test]
    fn max_chunks_fit_the_descriptor() {
        let chunks: Vec<Chunk> = (0..MAX_FIXED_CHUNKS)
            .map(|index| Chunk {
                len: CHUNK_SIZE,
                sha256: [index as u8; 32],
                blake3: [0xab; 32],
            })
            .collect();
        let manifest = Manifest {
            sliced: false,
            ocio: None,
            offsets: None,
            chunks,
            len: MAX_DATA,
            sha256: [0; 32],
            recipe: recipe(8),
        };
        let encoded = manifest.encode().expect("encode");
        assert!(encoded.len() <= MAX_DESCRIPTOR, "{}", encoded.len());
        let decoded = Manifest::decode(&encoded).expect("decode");
        assert_eq!(decoded.chunks.len(), MAX_FIXED_CHUNKS);
    }

    #[test]
    fn file_tails_fit_the_descriptor_and_require_an_extraction_receipt() {
        let leaf = |len| Chunk {
            len,
            sha256: [1; 32],
            blake3: [2; 32],
        };
        let mut m = Manifest {
            chunks: vec![leaf(CHUNK_SIZE); MAX_FIXED_CHUNKS - 1],
            len: 0,
            sha256: [0; 32],
            recipe: recipe(8),
            sliced: false,
            ocio: None,
            offsets: Some(vec![]),
        };
        m.chunks.extend(vec![leaf(17); MAX_TAILS]);
        m.len = m.chunks.iter().map(|c| u64::from(c.len)).sum();
        let encoded = m.encode().unwrap();
        assert!(encoded.len() <= MAX_DESCRIPTOR);
        let decoded = Manifest::decode(&encoded).unwrap();
        assert!(decoded.verify_framing(b"ordinary").is_err());
        assert!(
            decoded
                .verify_framing(ba_protocol::farm::linked::MAGIC)
                .is_ok()
        );
        let v1 = Manifest::from_bytes(b"ordinary", recipe(8)).unwrap();
        assert!(v1.verify_framing(ba_protocol::farm::linked::MAGIC).is_err());
        m.chunks.push(leaf(1));
        m.len += 1;
        assert!(m.encode().is_err());
    }
    #[test]
    fn native_bounds_are_independent_of_linked_file_tails() {
        // More than MAX_TAILS small slabs still fit one bounded descriptor.
        let mut m = Manifest {
            chunks: vec![Chunk::new(&[1; 64]); MAX_TAILS + 1],
            len: (MAX_TAILS as u64 + 1) * 64,
            sha256: [1; 32],
            recipe: recipe(1),
            sliced: true,
            offsets: Some(Vec::new()),
            ocio: Some([7; 32]),
        };
        assert!(Manifest::decode(&m.encode().unwrap()).is_ok());
        let rejected = |m: &Manifest| {
            let mut wire = vec![BSG1];
            wire.extend_from_slice(&m.ocio.unwrap());
            wire.extend(postcard::to_allocvec(m).unwrap());
            assert!(Manifest::decode(&wire).is_err());
        };
        m.recipe.width = 32_768;
        assert!(Manifest::decode(&m.encode().unwrap()).is_ok());
        m.recipe = recipe(1);
        m.chunks = vec![
            Chunk {
                len: CHUNK_SIZE,
                ..m.chunks[0]
            };
            300
        ];
        m.len = u64::from(CHUNK_SIZE) * 300;
        assert!(Manifest::decode(&m.encode().unwrap()).is_ok());
        m.len -= 1;
        rejected(&m);
    }

    fn input_bundle(spec: &[u8], files: &[(&str, &[u8])]) -> Vec<u8> {
        use ba_protocol::farm::remote_run::{BUNDLE_MAGIC, BUNDLE_VERSION};
        let mut out = Vec::new();
        out.extend_from_slice(BUNDLE_MAGIC);
        out.extend_from_slice(&BUNDLE_VERSION.to_le_bytes());
        out.extend_from_slice(&(spec.len() as u32).to_le_bytes());
        out.extend_from_slice(spec);
        out.extend_from_slice(&(files.len() as u32).to_le_bytes());
        for (rel, data) in files {
            out.extend_from_slice(&(rel.len() as u32).to_le_bytes());
            out.extend_from_slice(rel.as_bytes());
            out.extend_from_slice(&(data.len() as u64).to_le_bytes());
            out.extend_from_slice(blake3::hash(data).as_bytes());
            out.extend_from_slice(data);
        }
        out
    }

    #[test]
    fn input_bundle_keeps_large_asset_chunks_stable() -> Result<()> {
        let shared = payload(5 << 20);
        let a_shot = b"pub fn a_shot() -> i32 { 1 }";
        let b_shot = b"pub fn b_shot() -> i32 { 2_222_222 }";
        let bytes_a = input_bundle(
            b"spec-a",
            &[
                ("scripts/a_shot.blood", &a_shot[..]),
                ("assets/shared.bin", shared.as_slice()),
            ],
        );
        let bytes_b = input_bundle(
            b"spec-b-with-a-different-length",
            &[
                ("scripts/b_shot.blood", &b_shot[..]),
                ("assets/shared.bin", shared.as_slice()),
            ],
        );
        let manifest_a = Manifest::from_input_bundle_bytes(&bytes_a, recipe(8))?;
        let manifest_b = Manifest::from_input_bundle_bytes(&bytes_b, recipe(8))?;
        assert_ne!(manifest_a.chunks[0], manifest_b.chunks[0]);
        assert_ne!(manifest_a.chunks[1], manifest_b.chunks[1]);
        let shared_rel = "assets/shared.bin";
        let mut shared_header = Vec::new();
        shared_header.extend_from_slice(&(shared_rel.len() as u32).to_le_bytes());
        shared_header.extend_from_slice(shared_rel.as_bytes());
        shared_header.extend_from_slice(&(shared.len() as u64).to_le_bytes());
        shared_header.extend_from_slice(blake3::hash(&shared).as_bytes());
        let mut expected = vec![Chunk::new(&shared_header)];
        expected.extend(shared.chunks(CHUNK_SIZE as usize).map(Chunk::new));
        assert_eq!(&manifest_a.chunks[2..], expected.as_slice());
        assert_eq!(&manifest_b.chunks[2..], expected.as_slice());

        let encoded_a = manifest_a.encode()?;
        let decoded_a = Manifest::decode(&encoded_a)?;
        decoded_a.verify(&bytes_a)?;
        let encoded_b = manifest_b.encode()?;
        let decoded_b = Manifest::decode(&encoded_b)?;
        decoded_b.verify(&bytes_b)?;
        Ok(())
    }

    #[test]
    fn input_bundle_aligns_payload_for_duplicate_4mib_block_dedup() -> Result<()> {
        let block_len = CHUNK_SIZE as usize;
        let a = vec![0x11u8; block_len];
        let b = vec![0x22u8; block_len];
        let c = vec![0x33u8; block_len];
        let mut file = Vec::with_capacity(6 * block_len);
        for blk in [&a, &b, &c, &a, &b, &c] {
            file.extend_from_slice(blk);
        }
        let bundle = input_bundle(b"spec", &[("assets/blocks.bin", file.as_slice())]);
        let manifest = Manifest::from_input_bundle_bytes(&bundle, recipe(8))?;
        // [bundle header, entry header, A, B, C, A, B, C]
        let payload_chunks = &manifest.chunks[2..];
        assert_eq!(payload_chunks.len(), 6);
        let unique_payload: std::collections::BTreeSet<Hash> =
            payload_chunks.iter().map(|ch| ch.blake3).collect();
        assert_eq!(unique_payload.len(), 3);
        let decoded = Manifest::decode(&manifest.encode()?)?;
        decoded.verify(&bundle)?;
        Ok(())
    }
}
