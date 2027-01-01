//! Shared pure-Rust binary compression primitives for `BFLD` v2, `BSAT` v2,
//! and `BNST` v2 fluid caches.
//!
//! All encodings are packed, endian-independent little-endian byte streams.
//! Decompression uses checked arithmetic, incremental streaming growth, and
//! fallible reservation (`try_reserve` / `try_reserve_exact`) so corrupt or
//! hostile headers never trigger unbounded pre-allocation and never impose
//! arbitrary count or size ceilings on valid data.

use std::io::Read;

use half::f16;
use rayon::prelude::*;
use ruzstd::decoding::StreamingDecoder;
use ruzstd::encoding::{CompressionLevel, compress_to_vec};

use crate::error::{FluidError, FluidResult};

/// Uncompressed chunk payload.
pub(crate) const CODEC_RAW: u8 = 0;
/// Single-frame RFC 8878 Zstandard chunk payload.
pub(crate) const CODEC_ZSTD: u8 = 1;

/// Minimum raw chunk length worth sending through the Zstandard encoder.
const ZSTD_MIN_LEN: usize = 64;
/// Minimum total byte volume before dispatching chunk work onto Rayon.
const PARALLEL_BYTE_THRESHOLD: usize = 64 * 1024;
/// Minimum payload length before using Rayon-accelerated BLAKE3 hashing.
const BLAKE3_RAYON_THRESHOLD: usize = 1 << 20;
/// Streaming decompression read scratch size (fits comfortably in L1/L2 cache).
const DECODE_SCRATCH_LEN: usize = 64 * 1024;

#[inline]
fn invalid(message: impl Into<String>) -> FluidError {
    FluidError::InvalidGeometry(message.into())
}

/// Allocate an empty `Vec<T>` with exact capacity `len`, returning
/// [`FluidError::InvalidGeometry`] if the allocator cannot satisfy it.
pub(crate) fn try_vec_with_capacity<T>(len: usize, label: &str) -> FluidResult<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| invalid(format!("{label}: allocation of {len} elements failed")))?;
    Ok(out)
}

/// Allocate a `Vec<T>` of `len` copies of `value` using fallible reservation.
pub(crate) fn try_vec_repeat<T: Clone>(value: T, len: usize, label: &str) -> FluidResult<Vec<T>> {
    let mut out = try_vec_with_capacity(len, label)?;
    out.resize(len, value);
    Ok(out)
}

/// Copy `src` into a freshly allocated `Vec<u8>` using fallible reservation.
pub(crate) fn try_vec_copy(src: &[u8], label: &str) -> FluidResult<Vec<u8>> {
    let mut out = try_vec_with_capacity(src.len(), label)?;
    out.extend_from_slice(src);
    Ok(out)
}

/// Compute BLAKE3-256 over `prefix` immediately followed by `payload`.
///
/// `update_rayon` yields the exact same digest as `update`.
pub(crate) fn checksum_split(prefix: &[u8], payload: &[u8]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(prefix);
    if payload.len() >= BLAKE3_RAYON_THRESHOLD {
        hasher.update_rayon(payload);
    } else {
        hasher.update(payload);
    }
    *hasher.finalize().as_bytes()
}

// ---------------------------------------------------------------------------
// Bounds-checked little-endian cursor helpers
// ---------------------------------------------------------------------------

pub(crate) fn read_bytes<'a>(
    bytes: &'a [u8],
    offset: &mut usize,
    len: usize,
    label: &str,
) -> FluidResult<&'a [u8]> {
    let end = offset
        .checked_add(len)
        .ok_or_else(|| invalid(format!("{label}: offset overflow at byte {}", *offset)))?;
    let slice = bytes.get(*offset..end).ok_or_else(|| {
        invalid(format!(
            "{label}: truncated (need {len} bytes at byte {}, {} remain)",
            *offset,
            bytes.len().saturating_sub(*offset)
        ))
    })?;
    *offset = end;
    Ok(slice)
}

pub(crate) fn read_u8(bytes: &[u8], offset: &mut usize, label: &str) -> FluidResult<u8> {
    Ok(read_bytes(bytes, offset, 1, label)?[0])
}

pub(crate) fn read_u16_le(bytes: &[u8], offset: &mut usize, label: &str) -> FluidResult<u16> {
    let s = read_bytes(bytes, offset, 2, label)?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

pub(crate) fn read_u32_le(bytes: &[u8], offset: &mut usize, label: &str) -> FluidResult<u32> {
    let s = read_bytes(bytes, offset, 4, label)?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

pub(crate) fn read_u64_le(bytes: &[u8], offset: &mut usize, label: &str) -> FluidResult<u64> {
    let s = read_bytes(bytes, offset, 8, label)?;
    Ok(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

pub(crate) fn read_f32_le(bytes: &[u8], offset: &mut usize, label: &str) -> FluidResult<f32> {
    Ok(f32::from_bits(read_u32_le(bytes, offset, label)?))
}

// ---------------------------------------------------------------------------
// Framed chunk compression (raw or single-frame Zstandard)
// ---------------------------------------------------------------------------

/// Compress one chunk, storing it raw whenever compression does not shrink it.
pub(crate) fn encode_chunk(raw: &[u8]) -> (u8, Vec<u8>) {
    if raw.len() < ZSTD_MIN_LEN {
        return (CODEC_RAW, raw.to_vec());
    }
    let compressed = compress_to_vec(raw, CompressionLevel::Fastest);
    if compressed.len() < raw.len() {
        (CODEC_ZSTD, compressed)
    } else {
        (CODEC_RAW, raw.to_vec())
    }
}

/// Compress multiple independent chunks, using Rayon when total input is large.
/// Output order and bytes are strictly deterministic.
pub(crate) fn encode_chunks_parallel(raws: &[&[u8]]) -> Vec<(u8, Vec<u8>)> {
    let total: usize = raws.iter().fold(0usize, |acc, r| acc.saturating_add(r.len()));
    if raws.len() > 1 && total >= PARALLEL_BYTE_THRESHOLD {
        raws.par_iter().map(|raw| encode_chunk(raw)).collect()
    } else {
        raws.iter().map(|raw| encode_chunk(raw)).collect()
    }
}

/// Append an already-encoded chunk as `codec: u8`, `stored_len: u64` LE, `data`.
pub(crate) fn write_encoded_chunk(out: &mut Vec<u8>, codec: u8, data: &[u8]) {
    out.push(codec);
    out.extend_from_slice(&(data.len() as u64).to_le_bytes());
    out.extend_from_slice(data);
}

/// Read a framed chunk header and borrow its stored bytes without allocating.
pub(crate) fn read_chunk_slice<'a>(
    bytes: &'a [u8],
    offset: &mut usize,
    label: &str,
) -> FluidResult<(u8, &'a [u8])> {
    let codec = read_u8(bytes, offset, label)?;
    if codec != CODEC_RAW && codec != CODEC_ZSTD {
        return Err(invalid(format!("{label}: unknown chunk codec {codec}")));
    }
    let stored_len_u64 = read_u64_le(bytes, offset, label)?;
    let stored_len = usize::try_from(stored_len_u64)
        .map_err(|_| invalid(format!("{label}: chunk length {stored_len_u64} overflows usize")))?;
    let stored = read_bytes(bytes, offset, stored_len, label)?;
    Ok((codec, stored))
}

/// Decode a framed chunk whose exact uncompressed byte length is `expected_len`.
///
/// For Zstandard chunks, output memory grows incrementally as bytes actually
/// emerge from the stream, so a small crafted chunk claiming a huge
/// `expected_len` fails immediately without allocating `expected_len`.
pub(crate) fn decode_chunk_exact(
    codec: u8,
    stored: &[u8],
    expected_len: usize,
    label: &str,
) -> FluidResult<Vec<u8>> {
    match codec {
        CODEC_RAW => {
            if stored.len() != expected_len {
                return Err(invalid(format!(
                    "{label}: raw chunk length {} != expected {expected_len}",
                    stored.len()
                )));
            }
            try_vec_copy(stored, label)
        }
        CODEC_ZSTD => {
            if stored.is_empty() {
                return Err(invalid(format!("{label}: empty zstd chunk")));
            }
            let mut decoder = StreamingDecoder::new(stored)
                .map_err(|e| invalid(format!("{label}: invalid zstd header: {e}")))?;
            let initial = if expected_len == 0 {
                0
            } else {
                expected_len.min(stored.len().saturating_mul(4).max(4096))
            };
            let mut out = try_vec_with_capacity::<u8>(initial, label)?;
            let mut scratch = [0u8; DECODE_SCRATCH_LEN];
            while out.len() < expected_len {
                let want = (expected_len - out.len()).min(scratch.len());
                let n = decoder
                    .read(&mut scratch[..want])
                    .map_err(|e| invalid(format!("{label}: corrupt zstd stream: {e}")))?;
                if n == 0 {
                    return Err(invalid(format!(
                        "{label}: truncated zstd stream (decoded {} of {expected_len} bytes)",
                        out.len()
                    )));
                }
                if out.capacity() - out.len() < n {
                    let remaining = expected_len - out.len();
                    let grow = out.len().max(DECODE_SCRATCH_LEN).min(remaining).max(n);
                    out.try_reserve_exact(grow).map_err(|_| {
                        invalid(format!("{label}: allocation of {grow} bytes failed"))
                    })?;
                }
                out.extend_from_slice(&scratch[..n]);
            }
            let mut extra = [0u8; 1];
            let extra_n = decoder
                .read(&mut extra)
                .map_err(|e| invalid(format!("{label}: corrupt zstd trailer: {e}")))?;
            if extra_n != 0 {
                return Err(invalid(format!(
                    "{label}: zstd stream exceeds expected {expected_len} bytes"
                )));
            }
            if !decoder.decoder.is_finished() {
                return Err(invalid(format!("{label}: incomplete zstd frame")));
            }
            if let Some(expected_crc) = decoder.decoder.get_checksum_from_data()
                && decoder.decoder.get_calculated_checksum() != Some(expected_crc)
            {
                return Err(invalid(format!("{label}: zstd content checksum mismatch")));
            }
            if !decoder.get_ref().is_empty() {
                return Err(invalid(format!(
                    "{label}: {} trailing bytes after zstd frame",
                    decoder.get_ref().len()
                )));
            }
            Ok(out)
        }
        other => Err(invalid(format!("{label}: unknown chunk codec {other}"))),
    }
}

/// Decode multiple independent framed chunks, using Rayon when total stored
/// bytes are large. (Uses stored length, not untrusted expected length, to
/// decide parallelism.)
pub(crate) fn decode_chunks_parallel(
    specs: &[(u8, &[u8], usize, &str)],
) -> FluidResult<Vec<Vec<u8>>> {
    let total_stored: usize = specs
        .iter()
        .fold(0usize, |acc, (_, s, _, _)| acc.saturating_add(s.len()));
    if specs.len() > 1 && total_stored >= PARALLEL_BYTE_THRESHOLD {
        specs
            .par_iter()
            .map(|&(codec, stored, expected, label)| {
                decode_chunk_exact(codec, stored, expected, label)
            })
            .collect()
    } else {
        specs
            .iter()
            .map(|&(codec, stored, expected, label)| {
                decode_chunk_exact(codec, stored, expected, label)
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Zigzag, byte-shuffle, and delta/XOR column transforms (all explicit LE)
// ---------------------------------------------------------------------------

#[inline]
pub(crate) const fn zigzag_i16(v: i16) -> u16 {
    ((v << 1) ^ (v >> 15)) as u16
}

#[inline]
pub(crate) const fn unzigzag_u16(v: u16) -> i16 {
    ((v >> 1) as i16) ^ (-((v & 1) as i16))
}

#[inline]
pub(crate) const fn zigzag_i32(v: i32) -> u32 {
    ((v << 1) ^ (v >> 31)) as u32
}

#[inline]
pub(crate) const fn unzigzag_u32(v: u32) -> i32 {
    ((v >> 1) as i32) ^ (-((v & 1) as i32))
}

#[inline]
pub(crate) const fn zigzag_i64(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

#[inline]
pub(crate) const fn unzigzag_u64(v: u64) -> i64 {
    ((v >> 1) as i64) ^ (-((v & 1) as i64))
}

/// Byte-shuffle `u16` values into 2 contiguous LE byte planes (`2 * n` bytes).
pub(crate) fn shuffle_u16(values: &[u16]) -> Vec<u8> {
    let n = values.len();
    let mut out = vec![0u8; n * 2];
    let (p0, p1) = out.split_at_mut(n);
    for (i, &v) in values.iter().enumerate() {
        let b = v.to_le_bytes();
        p0[i] = b[0];
        p1[i] = b[1];
    }
    out
}

/// Inverse of [`shuffle_u16`].
pub(crate) fn unshuffle_u16(src: &[u8], n: usize, label: &str) -> FluidResult<Vec<u16>> {
    let expected = n
        .checked_mul(2)
        .ok_or_else(|| invalid(format!("{label}: u16 plane length overflow")))?;
    if src.len() != expected {
        return Err(invalid(format!(
            "{label}: expected {expected} bytes, got {}",
            src.len()
        )));
    }
    let (p0, p1) = src.split_at(n);
    let mut out = try_vec_with_capacity(n, label)?;
    for i in 0..n {
        out.push(u16::from_le_bytes([p0[i], p1[i]]));
    }
    Ok(out)
}

/// XOR-delta then 2-byte shuffle `u16` values (ideal for `f16` streams).
pub(crate) fn encode_u16_xor_shuf(values: &[u16]) -> Vec<u8> {
    let n = values.len();
    let mut out = vec![0u8; n * 2];
    let (p0, p1) = out.split_at_mut(n);
    let mut prev = 0u16;
    for (i, &v) in values.iter().enumerate() {
        let b = (v ^ prev).to_le_bytes();
        prev = v;
        p0[i] = b[0];
        p1[i] = b[1];
    }
    out
}

/// Inverse of [`encode_u16_xor_shuf`].
pub(crate) fn decode_u16_xor_shuf(src: &[u8], n: usize, label: &str) -> FluidResult<Vec<u16>> {
    let expected = n
        .checked_mul(2)
        .ok_or_else(|| invalid(format!("{label}: u16 plane length overflow")))?;
    if src.len() != expected {
        return Err(invalid(format!(
            "{label}: expected {expected} bytes, got {}",
            src.len()
        )));
    }
    let (p0, p1) = src.split_at(n);
    let mut out = try_vec_with_capacity(n, label)?;
    let mut prev = 0u16;
    for i in 0..n {
        let v = prev ^ u16::from_le_bytes([p0[i], p1[i]]);
        prev = v;
        out.push(v);
    }
    Ok(out)
}

/// Wrapping-delta + zigzag + 2-byte shuffle for `i16` values.
pub(crate) fn encode_i16_delta_shuf(values: &[i16]) -> Vec<u8> {
    let n = values.len();
    let mut out = vec![0u8; n * 2];
    let (p0, p1) = out.split_at_mut(n);
    let mut prev = 0i16;
    for (i, &v) in values.iter().enumerate() {
        let b = zigzag_i16(v.wrapping_sub(prev)).to_le_bytes();
        prev = v;
        p0[i] = b[0];
        p1[i] = b[1];
    }
    out
}

/// Inverse of [`encode_i16_delta_shuf`].
pub(crate) fn decode_i16_delta_shuf(src: &[u8], n: usize, label: &str) -> FluidResult<Vec<i16>> {
    let expected = n
        .checked_mul(2)
        .ok_or_else(|| invalid(format!("{label}: i16 plane length overflow")))?;
    if src.len() != expected {
        return Err(invalid(format!(
            "{label}: expected {expected} bytes, got {}",
            src.len()
        )));
    }
    let (p0, p1) = src.split_at(n);
    let mut out = try_vec_with_capacity(n, label)?;
    let mut prev = 0i16;
    for i in 0..n {
        let v = prev.wrapping_add(unzigzag_u16(u16::from_le_bytes([p0[i], p1[i]])));
        prev = v;
        out.push(v);
    }
    Ok(out)
}

/// Wrapping-delta + zigzag + 4-byte shuffle for `i32` values.
pub(crate) fn encode_i32_delta_shuf(values: &[i32]) -> Vec<u8> {
    let n = values.len();
    let mut out = vec![0u8; n * 4];
    let (p0, rest) = out.split_at_mut(n);
    let (p1, rest) = rest.split_at_mut(n);
    let (p2, p3) = rest.split_at_mut(n);
    let mut prev = 0i32;
    for (i, &v) in values.iter().enumerate() {
        let b = zigzag_i32(v.wrapping_sub(prev)).to_le_bytes();
        prev = v;
        p0[i] = b[0];
        p1[i] = b[1];
        p2[i] = b[2];
        p3[i] = b[3];
    }
    out
}

/// Inverse of [`encode_i32_delta_shuf`].
pub(crate) fn decode_i32_delta_shuf(src: &[u8], n: usize, label: &str) -> FluidResult<Vec<i32>> {
    let expected = n
        .checked_mul(4)
        .ok_or_else(|| invalid(format!("{label}: i32 plane length overflow")))?;
    if src.len() != expected {
        return Err(invalid(format!(
            "{label}: expected {expected} bytes, got {}",
            src.len()
        )));
    }
    let (p0, rest) = src.split_at(n);
    let (p1, rest) = rest.split_at(n);
    let (p2, p3) = rest.split_at(n);
    let mut out = try_vec_with_capacity(n, label)?;
    let mut prev = 0i32;
    for i in 0..n {
        let zz = u32::from_le_bytes([p0[i], p1[i], p2[i], p3[i]]);
        let v = prev.wrapping_add(unzigzag_u32(zz));
        prev = v;
        out.push(v);
    }
    Ok(out)
}

/// Wrapping-delta + zigzag + 4-byte shuffle for `u32` values (lossless for any
/// order, including unsorted/duplicate sequences and full `0..=u32::MAX`).
pub(crate) fn encode_u32_delta_shuf(values: &[u32]) -> Vec<u8> {
    let n = values.len();
    let mut out = vec![0u8; n * 4];
    let (p0, rest) = out.split_at_mut(n);
    let (p1, rest) = rest.split_at_mut(n);
    let (p2, p3) = rest.split_at_mut(n);
    let mut prev = 0u32;
    for (i, &v) in values.iter().enumerate() {
        let delta = v.wrapping_sub(prev) as i32;
        prev = v;
        let b = zigzag_i32(delta).to_le_bytes();
        p0[i] = b[0];
        p1[i] = b[1];
        p2[i] = b[2];
        p3[i] = b[3];
    }
    out
}

/// Inverse of [`encode_u32_delta_shuf`].
pub(crate) fn decode_u32_delta_shuf(src: &[u8], n: usize, label: &str) -> FluidResult<Vec<u32>> {
    let expected = n
        .checked_mul(4)
        .ok_or_else(|| invalid(format!("{label}: u32 plane length overflow")))?;
    if src.len() != expected {
        return Err(invalid(format!(
            "{label}: expected {expected} bytes, got {}",
            src.len()
        )));
    }
    let (p0, rest) = src.split_at(n);
    let (p1, rest) = rest.split_at(n);
    let (p2, p3) = rest.split_at(n);
    let mut out = try_vec_with_capacity(n, label)?;
    let mut prev = 0u32;
    for i in 0..n {
        let zz = u32::from_le_bytes([p0[i], p1[i], p2[i], p3[i]]);
        let v = prev.wrapping_add(unzigzag_u32(zz) as u32);
        prev = v;
        out.push(v);
    }
    Ok(out)
}

/// Wrapping-delta + zigzag + 8-byte shuffle for `u64` values.
pub(crate) fn encode_u64_delta_shuf(values: &[u64]) -> Vec<u8> {
    let n = values.len();
    let mut out = vec![0u8; n * 8];
    let (lo, hi) = out.split_at_mut(n * 4);
    let (p0, r) = lo.split_at_mut(n);
    let (p1, r) = r.split_at_mut(n);
    let (p2, p3) = r.split_at_mut(n);
    let (p4, r) = hi.split_at_mut(n);
    let (p5, r) = r.split_at_mut(n);
    let (p6, p7) = r.split_at_mut(n);
    let mut prev = 0u64;
    for (i, &v) in values.iter().enumerate() {
        let delta = v.wrapping_sub(prev) as i64;
        prev = v;
        let b = zigzag_i64(delta).to_le_bytes();
        p0[i] = b[0];
        p1[i] = b[1];
        p2[i] = b[2];
        p3[i] = b[3];
        p4[i] = b[4];
        p5[i] = b[5];
        p6[i] = b[6];
        p7[i] = b[7];
    }
    out
}

/// Inverse of [`encode_u64_delta_shuf`].
pub(crate) fn decode_u64_delta_shuf(src: &[u8], n: usize, label: &str) -> FluidResult<Vec<u64>> {
    let expected = n
        .checked_mul(8)
        .ok_or_else(|| invalid(format!("{label}: u64 plane length overflow")))?;
    if src.len() != expected {
        return Err(invalid(format!(
            "{label}: expected {expected} bytes, got {}",
            src.len()
        )));
    }
    let (lo, hi) = src.split_at(n * 4);
    let (p0, r) = lo.split_at(n);
    let (p1, r) = r.split_at(n);
    let (p2, p3) = r.split_at(n);
    let (p4, r) = hi.split_at(n);
    let (p5, r) = r.split_at(n);
    let (p6, p7) = r.split_at(n);
    let mut out = try_vec_with_capacity(n, label)?;
    let mut prev = 0u64;
    for i in 0..n {
        let zz = u64::from_le_bytes([p0[i], p1[i], p2[i], p3[i], p4[i], p5[i], p6[i], p7[i]]);
        let v = prev.wrapping_add(unzigzag_u64(zz) as u64);
        prev = v;
        out.push(v);
    }
    Ok(out)
}

/// Bit-exact `f32` XOR-delta + 4-byte shuffle (preserves `-0.0` and subnormals).
pub(crate) fn encode_f32_xor_shuf_iter(
    n: usize,
    iter: impl IntoIterator<Item = f32>,
) -> Vec<u8> {
    let mut out = vec![0u8; n * 4];
    let (p0, rest) = out.split_at_mut(n);
    let (p1, rest) = rest.split_at_mut(n);
    let (p2, p3) = rest.split_at_mut(n);
    let mut prev = 0u32;
    let mut count = 0usize;
    for v in iter {
        let bits = v.to_bits();
        let b = (bits ^ prev).to_le_bytes();
        prev = bits;
        p0[count] = b[0];
        p1[count] = b[1];
        p2[count] = b[2];
        p3[count] = b[3];
        count += 1;
    }
    debug_assert_eq!(count, n);
    out
}

/// Bit-exact `f32` XOR-delta + 4-byte shuffle for a slice.
pub(crate) fn encode_f32_xor_shuf(values: &[f32]) -> Vec<u8> {
    encode_f32_xor_shuf_iter(values.len(), values.iter().copied())
}

/// Inverse of [`encode_f32_xor_shuf`], rejecting any non-finite decoded float.
pub(crate) fn decode_f32_xor_shuf(src: &[u8], n: usize, label: &str) -> FluidResult<Vec<f32>> {
    let expected = n
        .checked_mul(4)
        .ok_or_else(|| invalid(format!("{label}: f32 plane length overflow")))?;
    if src.len() != expected {
        return Err(invalid(format!(
            "{label}: expected {expected} bytes, got {}",
            src.len()
        )));
    }
    let (p0, rest) = src.split_at(n);
    let (p1, rest) = rest.split_at(n);
    let (p2, p3) = rest.split_at(n);
    let mut out = try_vec_with_capacity(n, label)?;
    let mut prev = 0u32;
    for i in 0..n {
        let bits = prev ^ u32::from_le_bytes([p0[i], p1[i], p2[i], p3[i]]);
        prev = bits;
        let v = f32::from_bits(bits);
        if !v.is_finite() {
            return Err(invalid(format!("{label}: non-finite f32 at index {i}")));
        }
        out.push(v);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Quantized 3D positions (relative step, never a fixed global u16 box)
// ---------------------------------------------------------------------------

/// Try to quantize `points` to `i32` steps of size `step` around the AABB
/// midpoint. Returns `None` (so callers fall back cleanly to lossless `f32`)
/// if `step` is invalid, the midpoint is non-finite, or any coordinate exceeds
/// `[i32::MIN, i32::MAX]` steps or rounds back to a non-finite `f32`.
pub(crate) fn try_encode_quantized_vec3(
    points: &[[f32; 3]],
    step: f32,
) -> Option<([f32; 3], [Vec<u8>; 3])> {
    if points.is_empty() || !step.is_finite() || step <= 0.0 {
        return None;
    }
    let mut lo = points[0];
    let mut hi = points[0];
    for p in &points[1..] {
        for a in 0..3 {
            lo[a] = lo[a].min(p[a]);
            hi[a] = hi[a].max(p[a]);
        }
    }
    let mut origin = [0.0f32; 3];
    let step_d = f64::from(step);
    let min_q = f64::from(i32::MIN);
    let max_q = f64::from(i32::MAX);
    for a in 0..3 {
        let mid = ((f64::from(lo[a]) + f64::from(hi[a])) * 0.5) as f32;
        if !mid.is_finite() {
            return None;
        }
        let q_lo = ((f64::from(lo[a]) - f64::from(mid)) / step_d).round();
        let q_hi = ((f64::from(hi[a]) - f64::from(mid)) / step_d).round();
        if !q_lo.is_finite()
            || !q_hi.is_finite()
            || q_lo < min_q
            || q_hi > max_q
            || !((f64::from(mid) + q_lo * step_d) as f32).is_finite()
            || !((f64::from(mid) + q_hi * step_d) as f32).is_finite()
        {
            return None;
        }
        origin[a] = mid;
    }
    let n = points.len();
    let mut planes = [Vec::new(), Vec::new(), Vec::new()];
    let mut qbuf = vec![0i32; n];
    for a in 0..3 {
        let orig_d = f64::from(origin[a]);
        for (i, p) in points.iter().enumerate() {
            let q = ((f64::from(p[a]) - orig_d) / step_d).round();
            if !q.is_finite() || q < min_q || q > max_q {
                return None;
            }
            qbuf[i] = q as i32;
        }
        planes[a] = encode_i32_delta_shuf(&qbuf);
    }
    Some((origin, planes))
}

/// Choose a fallback quantization step (~1 ppm of max AABB extent) when a
/// caller selects visually lossless mode without providing a voxel pitch.
pub(crate) fn auto_pos_step(points: &[[f32; 3]]) -> Option<f32> {
    let first = *points.first()?;
    let mut lo = first;
    let mut hi = first;
    for p in &points[1..] {
        for a in 0..3 {
            lo[a] = lo[a].min(p[a]);
            hi[a] = hi[a].max(p[a]);
        }
    }
    let extent = (f64::from(hi[0]) - f64::from(lo[0]))
        .max(f64::from(hi[1]) - f64::from(lo[1]))
        .max(f64::from(hi[2]) - f64::from(lo[2]));
    if !extent.is_finite() || extent <= 0.0 {
        return None;
    }
    let step = (extent / f64::from(1u32 << 20)) as f32;
    (step.is_finite() && step > 0.0).then_some(step)
}

/// Decode one quantized coordinate axis produced by [`try_encode_quantized_vec3`].
pub(crate) fn decode_quantized_axis(
    src: &[u8],
    n: usize,
    origin: f32,
    step: f32,
    label: &str,
) -> FluidResult<Vec<f32>> {
    if !origin.is_finite() || !step.is_finite() || step <= 0.0 {
        return Err(invalid(format!(
            "{label}: invalid quantization origin ({origin}) or step ({step})"
        )));
    }
    let qs = decode_i32_delta_shuf(src, n, label)?;
    let orig_d = f64::from(origin);
    let step_d = f64::from(step);
    let mut out = try_vec_with_capacity(n, label)?;
    for (i, q) in qs.into_iter().enumerate() {
        let v = (orig_d + f64::from(q) * step_d) as f32;
        if !v.is_finite() {
            return Err(invalid(format!(
                "{label}: decoded position at index {i} is not finite"
            )));
        }
        out.push(v);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Octahedral snorm16 unit normals (oct16)
// ---------------------------------------------------------------------------

#[inline]
fn sign_not_zero(v: f32) -> f32 {
    if v >= 0.0 { 1.0 } else { -1.0 }
}

/// Encode a unit normal into signed-normalized 16-bit octahedral coordinates.
pub(crate) fn encode_oct16(n: [f32; 3]) -> [i16; 2] {
    let l1 = n[0].abs() + n[1].abs() + n[2].abs();
    if !l1.is_finite() || l1 <= 0.0 {
        return [0, 0];
    }
    let mut x = n[0] / l1;
    let mut y = n[1] / l1;
    if n[2] < 0.0 {
        let ox = (1.0 - y.abs()) * sign_not_zero(x);
        let oy = (1.0 - x.abs()) * sign_not_zero(y);
        x = ox;
        y = oy;
    }
    [
        (x.clamp(-1.0, 1.0) * 32767.0).round() as i16,
        (y.clamp(-1.0, 1.0) * 32767.0).round() as i16,
    ]
}

/// Decode signed-normalized 16-bit octahedral coordinates into a unit normal.
pub(crate) fn decode_oct16(ox: i16, oy: i16) -> [f32; 3] {
    let mut x = (f32::from(ox) / 32767.0).clamp(-1.0, 1.0);
    let mut y = (f32::from(oy) / 32767.0).clamp(-1.0, 1.0);
    let z = 1.0 - x.abs() - y.abs();
    if z < 0.0 {
        let nx = (1.0 - y.abs()) * sign_not_zero(x);
        let ny = (1.0 - x.abs()) * sign_not_zero(y);
        x = nx;
        y = ny;
    }
    let len = (x * x + y * y + z * z).sqrt();
    if len > 0.0 && len.is_finite() {
        [x / len, y / len, z / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}

// ---------------------------------------------------------------------------
// Half-precision (f16) and power-of-two scaled f16 helpers
// ---------------------------------------------------------------------------

/// Convert `v` to IEEE-754 `f16` bits, returning `None` if it overflows to
/// infinity or is non-finite.
#[inline]
pub(crate) fn f32_to_f16_finite(v: f32) -> Option<u16> {
    if !v.is_finite() || v.abs() > f16::MAX.to_f32() {
        return None;
    }
    let h = f16::from_f32(v);
    h.is_finite().then_some(h.to_bits())
}

/// Decode `f16` bits, rejecting NaN and infinity.
#[inline]
pub(crate) fn f16_bits_to_f32_finite(bits: u16, label: &str, index: usize) -> FluidResult<f32> {
    let h = f16::from_bits(bits);
    if !h.is_finite() {
        return Err(invalid(format!("{label}: non-finite f16 at index {index}")));
    }
    Ok(h.to_f32())
}

/// Try to encode `f32` values as `f16` XOR-delta + 2-byte shuffle. Returns
/// `None` if any value exceeds the finite `f16` range (`±65504`).
pub(crate) fn try_encode_f16_xor_shuf_iter(
    n: usize,
    iter: impl IntoIterator<Item = f32>,
) -> Option<Vec<u8>> {
    let mut bits = Vec::with_capacity(n);
    for v in iter {
        bits.push(f32_to_f16_finite(v)?);
    }
    debug_assert_eq!(bits.len(), n);
    Some(encode_u16_xor_shuf(&bits))
}

/// Decode an `f16` XOR-delta + 2-byte shuffled plane into finite `f32` values.
pub(crate) fn decode_f16_xor_shuf(src: &[u8], n: usize, label: &str) -> FluidResult<Vec<f32>> {
    let bits = decode_u16_xor_shuf(src, n, label)?;
    let mut out = try_vec_with_capacity(n, label)?;
    for (i, b) in bits.into_iter().enumerate() {
        out.push(f16_bits_to_f32_finite(b, label, i)?);
    }
    Ok(out)
}

/// Choose an exact power-of-two normal `f32` scale so that `max_abs / scale`
/// sits near `32768.0` (giving ~9 orders of magnitude of normal `f16` dynamic
/// range and ~12 including subnormals, with zero mantissa rounding from the
/// scale factor itself).
///
/// Returns `None` if `max_abs` is zero, non-finite, or so tiny/huge that a
/// normal `f32` power-of-two scale cannot represent it without losing normal
/// `f16` precision (callers should fall back to lossless `f32`).
pub(crate) fn scaled_f16_scale(max_abs: f32) -> Option<f32> {
    if !max_abs.is_finite() || max_abs <= 0.0 || !max_abs.is_normal() {
        return None;
    }
    let exp = ((max_abs.to_bits() >> 23) & 0xff) as i32 - 127;
    // max_abs is in [2^exp, 2^(exp+1)), so dividing by 2^(exp - 14) places
    // max_abs in [16384, 32768), safely inside finite f16 (<= 65504).
    let scale_exp = exp - 14;
    if !(-126..=127).contains(&scale_exp) {
        return None;
    }
    let scale = f32::from_bits(((scale_exp + 127) as u32) << 23);
    let ratio = f64::from(max_abs) / f64::from(scale);
    (scale.is_normal() && ratio <= 65504.0).then_some(scale)
}

/// Quantize a single finite `f32` using `scale` from [`scaled_f16_scale`].
/// When `toward_zero` is true, guarantees `|decoded| <= |v|` so clearance
/// limits never round upward past a wall.
#[inline]
pub(crate) fn quantize_scaled_f16(v: f32, scale: f32, toward_zero: bool) -> Option<u16> {
    if v == 0.0 {
        return Some(if v.is_sign_negative() { 0x8000 } else { 0 });
    }
    let scaled = (f64::from(v) / f64::from(scale)) as f32;
    let mut bits = f32_to_f16_finite(scaled)?;
    let scale_d = f64::from(scale);
    if toward_zero {
        let limit = v.abs();
        while (bits & 0x7fff) != 0 {
            let decoded = (f64::from(f16::from_bits(bits).to_f32()) * scale_d) as f32;
            if decoded.is_finite() && decoded.abs() <= limit {
                break;
            }
            bits -= 1;
        }
    }
    // Reject overflow and nonzero-to-zero underflow (including after
    // toward-zero adjustment) so callers fall back to exact f32 instead of
    // collapsing tiny positive values such as film_radius to zero.
    let decoded = (f64::from(f16::from_bits(bits).to_f32()) * scale_d) as f32;
    if !decoded.is_finite() || decoded == 0.0 {
        return None;
    }
    Some(bits)
}

/// Reconstruct a single `f32` from scaled `f16` bits, rejecting non-finite
/// inputs or outputs.
#[inline]
pub(crate) fn dequantize_scaled_f16(
    bits: u16,
    scale: f32,
    label: &str,
    index: usize,
) -> FluidResult<f32> {
    let h = f16_bits_to_f32_finite(bits, label, index)?;
    let v = (f64::from(h) * f64::from(scale)) as f32;
    if !v.is_finite() {
        return Err(invalid(format!(
            "{label}: scaled f16 overflow at index {index}"
        )));
    }
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_roundtrip_and_hostile_expected_len_does_not_oom() {
        let data: Vec<u8> = (0..10_000).map(|i| (i % 17) as u8).collect();
        let (codec, stored) = encode_chunk(&data);
        assert_eq!(codec, CODEC_ZSTD);
        assert!(stored.len() < data.len());
        assert_eq!(decode_chunk_exact(codec, &stored, data.len(), "t").unwrap(), data);
        // Wrong expected length (too small / too large / huge 1 TiB).
        assert!(decode_chunk_exact(codec, &stored, data.len() - 1, "t").is_err());
        assert!(decode_chunk_exact(codec, &stored, data.len() + 1, "t").is_err());
        assert!(decode_chunk_exact(codec, &stored, usize::MAX, "t").is_err());
        // Trailing byte after valid zstd frame is rejected.
        let mut trailing = stored.clone();
        trailing.push(0);
        assert!(decode_chunk_exact(codec, &trailing, data.len(), "t").is_err());
        // Unknown codec is rejected.
        assert!(decode_chunk_exact(99, &stored, data.len(), "t").is_err());
        // Raw chunk mismatch is rejected without allocating.
        assert!(decode_chunk_exact(CODEC_RAW, &[1, 2], usize::MAX, "t").is_err());
    }

    #[test]
    fn delta_and_xor_transforms_are_bit_exact() {
        let i32s = [0, i32::MIN, i32::MAX, -1, 1, 42, -42, i32::MIN, i32::MIN];
        let enc = encode_i32_delta_shuf(&i32s);
        assert_eq!(decode_i32_delta_shuf(&enc, i32s.len(), "i32").unwrap(), i32s);

        let u32s = [0, u32::MAX, 0, 1, 2, 3, 1_000_000, 5, u32::MAX];
        let enc = encode_u32_delta_shuf(&u32s);
        assert_eq!(decode_u32_delta_shuf(&enc, u32s.len(), "u32").unwrap(), u32s);

        let u64s = [0, u64::MAX, 1, 1 << 40, 7, u64::MAX - 1];
        let enc = encode_u64_delta_shuf(&u64s);
        assert_eq!(decode_u64_delta_shuf(&enc, u64s.len(), "u64").unwrap(), u64s);

        let i16s = [0, i16::MIN, i16::MAX, -32767, 32767, 13];
        let enc = encode_i16_delta_shuf(&i16s);
        assert_eq!(decode_i16_delta_shuf(&enc, i16s.len(), "i16").unwrap(), i16s);

        let f32s = [0.0, -0.0, f32::from_bits(1), -f32::from_bits(7), f32::MIN_POSITIVE, f32::MAX, f32::MIN, 0.1234567];
        let enc = encode_f32_xor_shuf(&f32s);
        let dec = decode_f32_xor_shuf(&enc, f32s.len(), "f32").unwrap();
        for (a, b) in f32s.iter().zip(&dec) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn scaled_f16_preserves_tiny_values_and_toward_zero_bound() {
        let max_abs = 5.3e-4_f32;
        let scale = scaled_f16_scale(max_abs).unwrap();
        for &v in &[5.8e-5_f32, 1.0e-9, 5.3e-4, 3.1e-6] {
            let b = quantize_scaled_f16(v, scale, false).unwrap();
            let d = dequantize_scaled_f16(b, scale, "s", 0).unwrap();
            assert!((d - v).abs() / v < 1e-3, "v={v} d={d}");
            let bz = quantize_scaled_f16(v, scale, true).unwrap();
            let dz = dequantize_scaled_f16(bz, scale, "s", 0).unwrap();
            assert!(dz <= v && dz > 0.0, "toward_zero violated: v={v} dz={dz}");
            assert!((v - dz) / v < 2e-3, "v={v} dz={dz}");
        }
        // Subnormal max_abs falls back cleanly to None (lossless f32).
        assert!(scaled_f16_scale(f32::from_bits(1)).is_none());
    }

    #[test]
    fn oct16_roundtrip_is_accurate_on_all_octants() {
        let dirs = [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.57735026, 0.57735026, 0.57735026],
            [-0.57735026, 0.57735026, -0.57735026],
            [0.3, -0.4, -0.8660254],
        ];
        for n in dirs {
            let [ox, oy] = encode_oct16(n);
            let d = decode_oct16(ox, oy);
            let dot = n[0] * d[0] + n[1] * d[1] + n[2] * d[2];
            assert!(dot > 0.999_999, "n={n:?} d={d:?} dot={dot}");
        }
    }
}