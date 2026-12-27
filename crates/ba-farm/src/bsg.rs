//! Bounded BSG1 descriptor + arena framing for farm payloads.
//!
//! The frame is a 24-byte fixed header followed by the unchanged BSG1
//! descriptor and tightly packed, 64-byte-aligned slab arena. The header only
//! records a magic tag, version, flags and the two component lengths; it never
//! carries paths, handles or free-form metadata. Both components are fully
//! validated before they are accepted: descriptor bounds/canonical table,
//! schema fingerprint, every slab digest, arena alignment and zero padding.
//!
//! Chunking keeps the header/descriptor separate from the slabs and restarts
//! 4 MiB leaves at every slab allocation (including its alignment padding), so
//! an unchanged static slab always produces identical manifest leaves across
//! otherwise unrelated frames.

use crate::{Hash, manifest::Chunk};
use anyhow::{Context, Result, bail, ensure};

pub use crate::capabilities::{Capabilities, ocio_hash};

/// Same `ba_scene_graph::wire::SCHEMA` digest as native/ba-cycles-worker/bsg_reader.cpp.
pub const SCHEMA_HASH: Hash = [
    0x6e, 0x98, 0x87, 0xd3, 0xe7, 0xbf, 0x01, 0x51, 0x49, 0x40, 0xc5, 0x5d, 0x1e, 0xd7, 0xb7, 0x53,
    0xf9, 0xbb, 0x57, 0x12, 0xc0, 0xae, 0x7d, 0x9b, 0x94, 0xb9, 0xd3, 0x81, 0x0f, 0x93, 0x14, 0x1d,
];

const FRAME_MAGIC: &[u8; 4] = b"BSGF";
const FRAME_VERSION: u16 = 1;
const FRAME_HEADER: usize = 24;
const DESCRIPTOR_HEADER: usize = 128;
const DESCRIPTOR_ENTRY: usize = 64;
const DESCRIPTOR_STRIDE: u32 = 64;
const ALIGNMENT: usize = 64;
const RAW_STRIDES: [u32; 10] = [1, 2, 4, 4, 4, 8, 12, 16, 12, 48];
const LEAF: usize = crate::manifest::CHUNK_SIZE as usize;

#[derive(Clone, Copy)]
struct Entry {
    hash: Hash,
    kind: u16,
    format: u16,
    stride: u32,
    count: u64,
    byte_len: u64,
}

struct Frame<'a> {
    descriptor: &'a [u8],
    arena: &'a [u8],
    prefix_len: usize,
    slab_ranges: Vec<std::ops::Range<usize>>,
}

fn read_u16(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes(bytes[at..at + 2].try_into().expect("checked header size"))
}

fn read_u32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("checked header size"))
}

fn read_u64(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().expect("checked header size"))
}

fn check_entry(entry: &Entry) -> Result<()> {
    let (format, stride) = match entry.kind {
        2 => (1, 48),
        5 => (1, 80),
        13 => {
            let index = usize::from(entry.format)
                .checked_sub(1)
                .context("invalid BSG1 raw format")?;
            let stride = *RAW_STRIDES.get(index).context("invalid BSG1 raw format")?;
            (entry.format, stride)
        }
        1..=17 => (1, 1),
        _ => bail!("unknown BSG1 slab kind {}", entry.kind),
    };
    ensure!(
        (entry.format, entry.stride) == (format, stride),
        "BSG1 slab format/stride mismatch"
    );
    ensure!(entry.hash != [0; 32], "null BSG1 slab hash");
    ensure!(
        entry.count <= i32::MAX as u64,
        "BSG1 slab count exceeds limit"
    );
    let expected = entry
        .count
        .checked_mul(u64::from(entry.stride))
        .context("BSG1 slab byte length overflow")?;
    ensure!(
        expected == entry.byte_len,
        "BSG1 slab count/stride disagrees with byte length"
    );
    Ok(())
}

fn slab_hash(entry: &Entry, bytes: &[u8]) -> Hash {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"BSG1/slab");
    hasher.update(&SCHEMA_HASH);
    hasher.update(&entry.kind.to_le_bytes());
    hasher.update(&entry.format.to_le_bytes());
    hasher.update(&entry.stride.to_le_bytes());
    hasher.update(&entry.count.to_le_bytes());
    hasher.update(&(bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
    hasher.finalize().into()
}

fn parse_descriptor(descriptor: &[u8]) -> Result<Vec<Entry>> {
    ensure!(
        descriptor.len() >= DESCRIPTOR_HEADER,
        "BSG1 descriptor is shorter than its header"
    );
    ensure!(&descriptor[..4] == b"BSG1", "bad BSG1 descriptor magic");
    ensure!(
        read_u16(descriptor, 4) == 1 && read_u16(descriptor, 6) == 0,
        "unsupported BSG1 descriptor version"
    );
    ensure!(
        read_u64(descriptor, 8) == 0,
        "BSG1 descriptor requires unsupported capabilities"
    );
    let count = read_u32(descriptor, 24) as usize;
    ensure!(
        count != 0,
        "BSG1 descriptor slab count {count} out of range"
    );
    ensure!(
        read_u32(descriptor, 28) == DESCRIPTOR_STRIDE,
        "BSG1 descriptor entry stride mismatch"
    );
    let expected_len = count
        .checked_mul(DESCRIPTOR_ENTRY)
        .and_then(|n| n.checked_add(DESCRIPTOR_HEADER))
        .context("BSG1 descriptor length overflow")?;
    ensure!(
        descriptor.len() == expected_len,
        "BSG1 descriptor length does not match slab count"
    );
    ensure!(
        &descriptor[64..96] == SCHEMA_HASH.as_slice(),
        "BSG1 schema mismatch"
    );
    let mut table = blake3::Hasher::new();
    table.update(b"BSG1/table");
    table.update(&descriptor[..96]);
    table.update(&descriptor[DESCRIPTOR_HEADER..]);
    let table_hash: Hash = table.finalize().into();
    ensure!(
        &descriptor[96..128] == table_hash.as_slice(),
        "BSG1 descriptor table digest mismatch"
    );

    let mut entries = Vec::with_capacity(count);
    let mut previous: Hash = [0; 32];
    let mut total = 0u64;
    for index in 0..count {
        let base = DESCRIPTOR_HEADER + index * DESCRIPTOR_ENTRY;
        let row = &descriptor[base..base + DESCRIPTOR_ENTRY];
        let hash: Hash = row[..32].try_into().expect("fixed slab hash");
        let entry = Entry {
            hash,
            kind: read_u16(row, 32),
            format: read_u16(row, 34),
            stride: read_u32(row, 36),
            count: read_u64(row, 40),
            byte_len: read_u64(row, 48),
        };
        ensure!(
            entry.hash > previous && read_u64(row, 56) == 0,
            "BSG1 slab order/reserved bits invalid"
        );
        check_entry(&entry)?;
        total = total
            .checked_add(entry.byte_len)
            .context("BSG1 descriptor slab length overflow")?;
        previous = entry.hash;
        entries.push(entry);
    }
    Ok(entries)
}

fn parse_arena(arena: &[u8], entries: &[Entry]) -> Result<Vec<std::ops::Range<usize>>> {
    let mut offset = 0usize;
    let mut ranges = Vec::with_capacity(entries.len());
    for (index, entry) in entries.iter().enumerate() {
        let len = usize::try_from(entry.byte_len)
            .context("BSG1 slab length does not fit in this address space")?;
        let end = offset
            .checked_add(len)
            .context("BSG1 arena offset overflow")?;
        ensure!(
            end <= arena.len(),
            "BSG1 arena is truncated at slab {index}"
        );
        let payload = &arena[offset..end];
        ensure!(
            slab_hash(entry, payload) == entry.hash,
            "BSG1 slab {index} digest mismatch"
        );
        let padding = if len == 0 {
            ALIGNMENT
        } else {
            (ALIGNMENT - len % ALIGNMENT) % ALIGNMENT
        };
        let padded_end = end
            .checked_add(padding)
            .context("BSG1 arena padding overflow")?;
        let allocation_end = if index + 1 < entries.len() {
            ensure!(
                padded_end <= arena.len(),
                "BSG1 arena is truncated in padding after slab {index}"
            );
            ensure!(
                arena[end..padded_end].iter().all(|&byte| byte == 0),
                "BSG1 arena has nonzero padding after slab {index}"
            );
            padded_end
        } else if end == arena.len() {
            // Match the native file reader: a tightly trimmed final allocation
            // has no padding, while a padded one must be complete and zeroed.
            end
        } else {
            ensure!(
                padded_end == arena.len(),
                "BSG1 arena final allocation has wrong padding length"
            );
            ensure!(
                arena[end..padded_end].iter().all(|&byte| byte == 0),
                "BSG1 arena has nonzero final padding"
            );
            padded_end
        };
        ranges.push(offset..allocation_end);
        offset = allocation_end;
    }
    ensure!(offset == arena.len(), "BSG1 arena length mismatch");
    Ok(ranges)
}

fn parse_frame(bytes: &[u8]) -> Result<Frame<'_>> {
    ensure!(
        bytes.len() >= FRAME_HEADER,
        "BSG1 frame is shorter than its header"
    );
    ensure!(&bytes[..4] == FRAME_MAGIC, "bad BSG1 frame magic");
    ensure!(
        read_u16(bytes, 4) == FRAME_VERSION,
        "unsupported BSG1 frame version"
    );
    ensure!(read_u16(bytes, 6) == 0, "unsupported BSG1 frame flags");
    let descriptor_len = usize::try_from(read_u64(bytes, 8))
        .context("BSG1 frame descriptor length does not fit in memory")?;
    let arena_len = usize::try_from(read_u64(bytes, 16))
        .context("BSG1 frame arena length does not fit in memory")?;
    let prefix_len = FRAME_HEADER
        .checked_add(descriptor_len)
        .context("BSG1 frame descriptor offset overflow")?;
    let total = prefix_len
        .checked_add(arena_len)
        .context("BSG1 frame length overflow")?;
    ensure!(
        total == bytes.len(),
        "BSG1 frame length disagrees with its header"
    );
    ensure!(
        u64::try_from(total).context("BSG1 frame size overflow")? <= crate::manifest::MAX_DATA,
        "BSG1 frame exceeds payload limit"
    );
    let descriptor = &bytes[FRAME_HEADER..prefix_len];
    let arena = &bytes[prefix_len..];
    let entries = parse_descriptor(descriptor)?;
    let slab_ranges = parse_arena(arena, &entries)?;
    Ok(Frame {
        descriptor,
        arena,
        prefix_len,
        slab_ranges,
    })
}

/// Validate and frame an exact BSG1 descriptor and its slab arena.
///
/// The descriptor and arena bytes are preserved verbatim; only the fixed
/// length header is prepended.
pub fn pack(descriptor: &[u8], arena: &[u8]) -> Result<Vec<u8>> {
    let total = FRAME_HEADER
        .checked_add(descriptor.len())
        .and_then(|n| n.checked_add(arena.len()))
        .context("BSG1 frame size overflow")?;
    let mut out = Vec::new();
    let entries = parse_descriptor(descriptor)?;
    parse_arena(arena, &entries)?;
    ensure!(
        u64::try_from(total).context("BSG1 frame size overflow")? <= crate::manifest::MAX_DATA,
        "BSG1 frame exceeds payload limit"
    );
    out.reserve_exact(total);
    write_frame_unchecked(descriptor, arena, &mut out)?;
    Ok(out)
}

/// Validate and stream a framed BSG1 descriptor and slab arena directly into
/// `out` with O(1) memory (no full-arena heap `Vec<u8>`). Returns bytes written.
pub fn pack_to_writer(
    descriptor: &[u8],
    arena: &[u8],
    out: &mut impl std::io::Write,
) -> Result<u64> {
    let entries = parse_descriptor(descriptor)?;
    parse_arena(arena, &entries)?;
    let total = (FRAME_HEADER as u64)
        .checked_add(u64::try_from(descriptor.len()).context("BSG1 descriptor too large")?)
        .and_then(|n| n.checked_add(u64::try_from(arena.len()).ok()?))
        .context("BSG1 frame size overflow")?;
    ensure!(
        total <= crate::manifest::MAX_DATA,
        "BSG1 frame exceeds payload limit"
    );
    write_frame_unchecked(descriptor, arena, out)?;
    Ok(total)
}

fn write_frame_unchecked(
    descriptor: &[u8],
    arena: &[u8],
    out: &mut impl std::io::Write,
) -> Result<()> {
    let descriptor_len = u64::try_from(descriptor.len()).context("BSG1 descriptor too large")?;
    let arena_len = u64::try_from(arena.len()).context("BSG1 arena too large")?;
    let mut header = [0u8; FRAME_HEADER];
    header[..4].copy_from_slice(FRAME_MAGIC);
    header[4..6].copy_from_slice(&FRAME_VERSION.to_le_bytes());
    header[6..8].copy_from_slice(&0u16.to_le_bytes());
    header[8..16].copy_from_slice(&descriptor_len.to_le_bytes());
    header[16..24].copy_from_slice(&arena_len.to_le_bytes());
    out.write_all(&header)?;
    out.write_all(descriptor)?;
    out.write_all(arena)?;
    Ok(())
}

/// Validate a frame and borrow its exact descriptor and arena byte ranges.
pub fn unpack(bytes: &[u8]) -> Result<(&[u8], &[u8])> {
    let frame = parse_frame(bytes)?;
    Ok((frame.descriptor, frame.arena))
}

fn push_leaves(out: &mut Vec<Chunk>, bytes: &[u8]) {
    for leaf in bytes.chunks(LEAF) {
        out.push(Chunk::new(leaf));
    }
}

/// Split a validated frame into manifest leaves.
///
/// The header/descriptor prefix is chunked separately, then every slab
/// allocation (payload plus alignment padding, if present) starts a fresh
/// chunk stream with at most [`crate::manifest::CHUNK_SIZE`] bytes per leaf.
pub(crate) fn chunks(bytes: &[u8]) -> Result<Vec<Chunk>> {
    let frame = parse_frame(bytes)?;
    let mut out = Vec::new();
    push_leaves(&mut out, &bytes[..frame.prefix_len]);
    for range in &frame.slab_ranges {
        push_leaves(&mut out, &frame.arena[range.clone()]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slab(kind: u16, format: u16, stride: u32, data: Vec<u8>) -> (Entry, Vec<u8>) {
        assert!(stride != 0 && data.len().is_multiple_of(stride as usize));
        let mut entry = Entry {
            hash: [0; 32],
            kind,
            format,
            stride,
            count: (data.len() / stride as usize) as u64,
            byte_len: data.len() as u64,
        };
        entry.hash = slab_hash(&entry, &data);
        (entry, data)
    }

    fn build(mut slabs: Vec<(Entry, Vec<u8>)>, revision: u64) -> (Vec<u8>, Vec<u8>) {
        slabs.sort_by_key(|(entry, _)| entry.hash);
        let mut header = Vec::new();
        header.extend_from_slice(b"BSG1");
        header.extend_from_slice(&1u16.to_le_bytes());
        header.extend_from_slice(&0u16.to_le_bytes());
        header.extend_from_slice(&0u64.to_le_bytes());
        header.extend_from_slice(&revision.to_le_bytes());
        header.extend_from_slice(&(slabs.len() as u32).to_le_bytes());
        header.extend_from_slice(&64u32.to_le_bytes());
        header.extend_from_slice(&[7u8; 32]);
        header.extend_from_slice(&SCHEMA_HASH);
        assert_eq!(header.len(), 96);
        let mut table = Vec::new();
        let mut arena = Vec::new();
        for (entry, data) in &slabs {
            table.extend_from_slice(&entry.hash);
            table.extend_from_slice(&entry.kind.to_le_bytes());
            table.extend_from_slice(&entry.format.to_le_bytes());
            table.extend_from_slice(&entry.stride.to_le_bytes());
            table.extend_from_slice(&entry.count.to_le_bytes());
            table.extend_from_slice(&entry.byte_len.to_le_bytes());
            table.extend_from_slice(&0u64.to_le_bytes());
            let start = arena.len();
            arena.extend_from_slice(data);
            let padding = if data.is_empty() {
                64
            } else {
                (64 - data.len() % 64) % 64
            };
            arena.resize(start + data.len() + padding, 0);
        }
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"BSG1/table");
        hasher.update(&header);
        hasher.update(&table);
        let table_hash: Hash = hasher.finalize().into();
        let mut descriptor = header;
        descriptor.extend_from_slice(&table_hash);
        descriptor.extend_from_slice(&table);
        (descriptor, arena)
    }

    fn resign(descriptor: &mut [u8]) {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"BSG1/table");
        hasher.update(&descriptor[..96]);
        hasher.update(&descriptor[128..]);
        descriptor[96..128].copy_from_slice(hasher.finalize().as_bytes());
    }

    fn assert_chunks_reassemble(frame: &[u8], chunks: &[Chunk]) {
        let mut offset = 0;
        for chunk in chunks {
            let end = offset + chunk.len as usize;
            chunk.check(&frame[offset..end]).expect("chunk check");
            offset = end;
        }
        assert_eq!(offset, frame.len());
    }

    #[test]
    fn roundtrip_preserves_both_components() {
        let (descriptor, arena) = build(
            vec![
                slab(10, 1, 1, b"render settings".to_vec()),
                slab(13, 1, 1, vec![1, 2, 3, 4, 5]),
                slab(2, 1, 48, vec![9; 96]),
            ],
            42,
        );
        let framed = pack(&descriptor, &arena).expect("pack");
        assert_eq!(framed.len(), FRAME_HEADER + descriptor.len() + arena.len());
        let (got_descriptor, got_arena) = unpack(&framed).expect("unpack");
        assert_eq!(got_descriptor, descriptor);
        assert_eq!(got_arena, arena);
        let chunks = chunks(&framed).expect("chunks");
        assert_chunks_reassemble(&framed, &chunks);
    }

    #[test]
    fn trimmed_final_allocation_and_empty_slab_are_accepted() {
        let (descriptor, mut arena) = build(vec![slab(10, 1, 1, b"hello".to_vec())], 1);
        assert_eq!(arena.len(), 64);
        arena.truncate(5);
        let framed = pack(&descriptor, &arena).expect("trimmed final");
        let (_, got) = unpack(&framed).expect("unpack trimmed");
        assert_eq!(got, b"hello");
        assert_chunks_reassemble(&framed, &chunks(&framed).expect("chunks trimmed"));

        let (descriptor, _) = build(vec![slab(10, 1, 1, Vec::new())], 1);
        let framed = pack(&descriptor, &[]).expect("empty slab trimmed");
        let (_, got) = unpack(&framed).expect("unpack empty");
        assert!(got.is_empty());

        let (descriptor, arena) = build(vec![slab(10, 1, 1, Vec::new())], 1);
        assert_eq!(arena.len(), 64);
        let framed = pack(&descriptor, &arena).expect("empty slab padded");
        assert_eq!(unpack(&framed).expect("unpack padded").1.len(), 64);
    }

    #[test]
    fn leaves_restart_at_slabs_and_static_slabs_dedup() {
        let big = vec![0x5a; LEAF + 100];
        let slabs = vec![
            slab(10, 1, 1, b"small one".to_vec()),
            slab(13, 1, 1, big),
            slab(14, 1, 1, b"another".to_vec()),
        ];
        let (descriptor, arena) = build(slabs.clone(), 1);
        let first = pack(&descriptor, &arena).expect("first frame");
        let (descriptor2, arena2) = build(slabs, 2);
        let second = pack(&descriptor2, &arena2).expect("second frame");
        assert_eq!(arena, arena2);

        let left = chunks(&first).expect("left chunks");
        let right = chunks(&second).expect("right chunks");
        assert_chunks_reassemble(&first, &left);
        assert_chunks_reassemble(&second, &right);
        assert_eq!(left.len(), right.len());
        // Header + descriptor changes with the revision; every slab leaf is
        // identical, including the split big slab and its padded tail.
        assert_ne!(left[0].blake3, right[0].blake3);
        assert_eq!(&left[1..], &right[1..]);
        let lengths: Vec<u32> = left.iter().map(|chunk| chunk.len).collect();
        assert_eq!(lengths.iter().filter(|&&len| len == LEAF as u32).count(), 1);
        assert_eq!(lengths.iter().filter(|&&len| len == 128).count(), 1);
        assert!(
            left.iter()
                .all(|chunk| chunk.len > 0 && chunk.len <= LEAF as u32)
        );
    }

    #[test]
    fn rejects_bad_frame_header_and_lengths() {
        let (descriptor, arena) = build(vec![slab(10, 1, 1, b"frame".to_vec())], 3);
        let framed = pack(&descriptor, &arena).expect("pack");
        assert!(unpack(&[]).is_err());
        assert!(unpack(&framed[..FRAME_HEADER - 1]).is_err());
        for index in 0..4 {
            let mut bad = framed.clone();
            bad[index] ^= 0xff;
            assert!(unpack(&bad).is_err());
        }
        let mut bad = framed.clone();
        bad[4] ^= 1;
        assert!(unpack(&bad).is_err());
        let mut bad = framed.clone();
        bad[6] = 1;
        assert!(unpack(&bad).is_err());
        let mut bad = framed.clone();
        bad[8..16].copy_from_slice(&(descriptor.len() as u64 + 1).to_le_bytes());
        assert!(unpack(&bad).is_err());
        let mut bad = framed.clone();
        bad.push(0);
        assert!(unpack(&bad).is_err());
        assert!(chunks(&framed[..framed.len() - 1]).is_err());
    }

    #[test]
    fn rejects_bad_descriptors() {
        let (descriptor, arena) = build(
            vec![
                slab(10, 1, 1, b"alpha".to_vec()),
                slab(14, 1, 1, b"beta".to_vec()),
            ],
            5,
        );
        let framed = pack(&descriptor, &arena).expect("pack");
        assert!(unpack(&framed).is_ok());

        let mut bad = descriptor.clone();
        bad[64] ^= 1;
        resign(&mut bad);
        assert!(pack(&bad, &arena).is_err(), "schema");

        let mut bad = descriptor.clone();
        bad[96] ^= 1;
        assert!(pack(&bad, &arena).is_err(), "table digest");

        let mut bad = descriptor.clone();
        bad[8] = 1;
        assert!(pack(&bad, &arena).is_err(), "required capabilities");

        let mut bad = descriptor.clone();
        bad[4] = 2;
        assert!(pack(&bad, &arena).is_err(), "descriptor version");

        let mut bad = descriptor.clone();
        bad[24] = 0;
        assert!(pack(&bad, &arena).is_err(), "zero slabs");

        let mut bad = descriptor.clone();
        bad[28] = 32;
        assert!(pack(&bad, &arena).is_err(), "entry stride");

        let mut bad = descriptor.clone();
        bad.pop();
        assert!(pack(&bad, &arena).is_err(), "truncated descriptor");

        let mut bad = descriptor.clone();
        bad[128 + 32] ^= 0xff;
        resign(&mut bad);
        assert!(pack(&bad, &arena).is_err(), "invalid kind");

        let mut bad = descriptor.clone();
        bad[128 + 36] ^= 1;
        resign(&mut bad);
        assert!(pack(&bad, &arena).is_err(), "format/stride");

        let mut bad = descriptor.clone();
        bad[128 + 40] ^= 1;
        resign(&mut bad);
        assert!(pack(&bad, &arena).is_err(), "count/byte_len");

        let mut bad = descriptor.clone();
        bad[128 + 56] = 1;
        resign(&mut bad);
        assert!(pack(&bad, &arena).is_err(), "reserved bits");

        let mut bad = descriptor.clone();
        bad[128 + 64..128 + 96].copy_from_slice(&descriptor[128..128 + 32]);
        resign(&mut bad);
        assert!(pack(&bad, &arena).is_err(), "duplicate hash order");

        let mut raw = slab(13, 11, 1, vec![]);
        raw.0.kind = 13;
        raw.0.format = 11;
        raw.0.stride = 1;
        raw.0.hash = slab_hash(&raw.0, &raw.1);
        let (bad, empty) = build(vec![raw], 1);
        assert!(pack(&bad, &empty).is_err(), "unknown raw format");
    }

    #[test]
    fn rejects_bad_arenas() {
        let (descriptor, arena) = build(
            vec![
                slab(10, 1, 1, b"first payload".to_vec()),
                slab(14, 1, 1, b"second payload".to_vec()),
            ],
            9,
        );
        let framed = pack(&descriptor, &arena).expect("pack");

        let mut bad = arena.clone();
        bad[0] ^= 1;
        assert!(pack(&descriptor, &bad).is_err(), "slab digest");
        assert!(unpack(&pack(&descriptor, &arena).unwrap()).is_ok());
        let mut tampered_frame = framed.clone();
        tampered_frame[FRAME_HEADER + descriptor.len()] ^= 1;
        assert!(unpack(&tampered_frame).is_err(), "frame slab digest");

        let mut bad = arena.clone();
        bad.pop();
        assert!(pack(&descriptor, &bad).is_err(), "truncated arena");

        let mut bad = arena.clone();
        bad.push(0);
        assert!(pack(&descriptor, &bad).is_err(), "trailing arena bytes");

        // Mutating any alignment padding after a slab is rejected.
        let padding_offset = 13; // first payload is 13 bytes, padded to 64
        let mut bad = arena.clone();
        bad[padding_offset] = 1;
        assert!(pack(&descriptor, &bad).is_err(), "nonzero padding");

        // A nonzero final padded tail is also rejected.
        let (single_desc, single_arena) = build(vec![slab(10, 1, 1, b"abc".to_vec())], 1);
        assert_eq!(single_arena.len(), 64);
        let mut bad = single_arena.clone();
        bad[63] = 1;
        assert!(pack(&single_desc, &bad).is_err(), "nonzero final padding");

        // Truncating a slab payload is rejected; the slab boundaries cannot
        // silently follow the shorter buffer because the digest disagrees.
        let (desc_empty, _) = build(vec![slab(10, 1, 1, Vec::new())], 1);
        assert!(pack(&desc_empty, &[1]).is_err(), "partial empty padding");
    }
}
