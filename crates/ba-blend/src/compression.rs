//! The slice path borrows raw data. The reader path decompresses directly
//! into the backing store, including Blender's concatenated zstd frames.
use crate::{Error, Result};
use flate2::read::MultiGzDecoder;
use ruzstd::{
    decoding::{FrameDecoder, StreamingDecoder},
    encoding::{CompressionLevel, compress_to_vec},
};
use std::{
    borrow::Cow,
    io::{self, Read},
    panic::{AssertUnwindSafe, catch_unwind},
};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Compression {
    Raw,
    Zstd,
}

pub(crate) fn decode(input: &[u8], limit: usize) -> Result<Cow<'_, [u8]>> {
    if input.starts_with(b"BLENDER") {
        return Ok(Cow::Borrowed(input));
    }
    if let Some(result) = catch_unwind(|| seekable(input, limit))
        .map_err(|_| Error::Invalid("invalid seekable stream"))?
    {
        return result.map(Cow::Owned);
    }
    read(input, limit).map(Cow::Owned)
}

pub(crate) fn encode(input: &[u8], mode: Compression) -> Result<Vec<u8>> {
    match mode {
        Compression::Raw => Ok(input.to_vec()),
        Compression::Zstd => catch_unwind(|| compress_to_vec(input, CompressionLevel::Fastest))
            .map_err(|_| Error::Invalid("zstd compression failed")),
    }
}

fn append(source: impl Read, out: &mut Vec<u8>, limit: usize) -> Result<()> {
    let remaining = limit.saturating_sub(out.len());
    source
        .take((remaining as u64).saturating_add(1))
        .read_to_end(out)?;
    if out.len() > limit {
        return Err(Error::Invalid("decompression limit exceeded"));
    }
    Ok(())
}

pub(crate) fn read(mut source: impl Read, limit: usize) -> Result<Vec<u8>> {
    let mut prefix = [0; 4];
    source.read_exact(&mut prefix)?;
    let mut out = Vec::new();
    if prefix == *b"BLEN" {
        append(prefix.as_slice().chain(source), &mut out, limit)?;
        return Ok(out);
    }
    // Third-party decompressors are isolated from callers even on a malformed
    // entropy stream. Never allocate based on an advertised frame content size.
    catch_unwind(AssertUnwindSafe(|| {
        if prefix.starts_with(&[0x1f, 0x8b, 8]) {
            append(
                MultiGzDecoder::new(prefix.as_slice().chain(source)),
                &mut out,
                limit,
            )?;
        } else {
            loop {
                match u32::from_le_bytes(prefix) {
                    0xfd2f_b528 => {
                        let before = out.len();
                        let remaining = limit - before;
                        let (head, n, window) = frame_prefix(&mut source, remaining)?;
                        let input = head[..n].chain(&mut source);
                        // A fresh decoder grows its ring on demand. Resetting
                        // a previous decoder reserves the full declared window.
                        let mut decoder = FrameDecoder::new();
                        decoder.set_max_window_size(window);
                        let stream = StreamingDecoder::new_with_decoder(input, &mut decoder)
                            .map_err(|_| Error::Invalid("bad zstd frame"))?;
                        if stream.decoder.content_size() > remaining as u64 {
                            return Err(Error::Invalid("zstd size exceeds limit"));
                        }
                        append(stream, &mut out, limit)?;
                        verify_frame(&decoder, head[4], out.len() - before)?;
                    }
                    // Blender appends a skippable seek table.
                    0x184d_2a50..=0x184d_2a5f => {
                        let mut size = [0; 4];
                        source.read_exact(&mut size)?;
                        let n = u64::from(u32::from_le_bytes(size));
                        if io::copy(&mut source.by_ref().take(n), &mut io::sink())? != n {
                            return Err(Error::Invalid("truncated zstd seek table"));
                        }
                    }
                    _ => return Err(Error::Invalid("unknown file or compression header")),
                }
                if source.read(&mut prefix[..1])? == 0 {
                    break;
                }
                source.read_exact(&mut prefix[1..])?;
            }
        }
        Ok(out)
    }))
    .map_err(|_| Error::Invalid("invalid compressed stream"))?
}

// The advertised window for a streaming compressor may be much larger
// than its entire output. No valid backreference can extend further than
// the maximum number of bytes left to produce. Bound the history to the
// next representable window above that budget (minimum 1 KiB).
fn window_size(wd: u8) -> u64 {
    (8 + u64::from(wd & 7)) << (7 + (wd >> 3))
}

fn frame_prefix(source: &mut impl Read, remaining: usize) -> Result<([u8; 6], usize, u64)> {
    let mut prefix = [0x28, 0xb5, 0x2f, 0xfd, 0, 0];
    source.read_exact(&mut prefix[4..5])?;
    if prefix[4] & 0x20 != 0 {
        // For a single-segment frame window == decoded size. ruzstd
        // checks this limit before allocating the history.
        return Ok((prefix, 5, remaining as u64));
    }
    source.read_exact(&mut prefix[5..])?;
    if usize::try_from(window_size(prefix[5])).is_err() {
        return Err(Error::Invalid("unsupported zstd window"));
    }
    if let Some(wd) = (0..prefix[5]).find(|&wd| window_size(wd) >= remaining as u64) {
        prefix[5] = wd;
    }
    Ok((prefix, 6, window_size(prefix[5])))
}

fn verify_frame(decoder: &FrameDecoder, descriptor: u8, produced: usize) -> Result<()> {
    if descriptor & 0xe0 != 0 && decoder.content_size() != produced as u64 {
        return Err(Error::Invalid("zstd content size mismatch"));
    }
    if let Some(expected) = decoder.get_checksum_from_data()
        && decoder.get_calculated_checksum() != Some(expected)
    {
        return Err(Error::Invalid("zstd checksum mismatch"));
    }
    Ok(())
}
/// Blender stores a seek table (zstd contrib/seekable_format) after its
/// independent frames. For large inputs use it to partition one destination
/// buffer among a bounded number of decoders. Other streams take the serial
/// path. Table entries are hints: check every frame consumes exactly its
/// advertised input and output before publishing the buffer.
fn seekable(input: &[u8], limit: usize) -> Option<Result<Vec<u8>>> {
    let word = |bytes: &[u8]| u32::from_le_bytes(bytes.try_into().unwrap()) as usize;
    let footer = input.last_chunk::<9>()?;
    if footer[4..] != [0, 0xb1, 0xea, 0x92, 0x8f] {
        return None;
    }
    let n = word(&footer[..4]);
    if n < 4 {
        return None;
    }
    let start = input
        .len()
        .checked_sub(n.checked_mul(8)?.checked_add(17)?)?;
    let (data, table) = input.split_at(start);
    if table[..4] != [0x5e, 0x2a, 0x4d, 0x18] || word(&table[4..8]) != n * 8 + 9 {
        return None;
    }
    let entries = table[8..8 + n * 8].as_chunks::<8>().0;
    let (mut compressed, mut size) = (0usize, 0usize);
    for record in entries {
        let len = word(&record[4..]);
        if !data
            .get(compressed..)?
            .starts_with(&[0x28, 0xb5, 0x2f, 0xfd])
        {
            return None;
        }
        compressed = compressed.checked_add(word(&record[..4]))?;
        size = size.checked_add(len)?;
    }
    if compressed != data.len()
        || size < 4 << 20
        || size > limit
        || size > data.len().saturating_mul(16)
    {
        return None;
    }
    let workers = std::thread::available_parallelism().ok()?.get().min(8);
    if workers < 2 {
        return None;
    }
    let mut out = Vec::new();
    out.try_reserve_exact(size).ok()?;
    out.resize(size, 0);
    let result = std::thread::scope(|scope| -> Result<()> {
        let mut threads = Vec::new();
        let mut output = &mut out[..];
        let mut source = data;
        for chunk in entries.chunks(n.div_ceil(workers)) {
            let count = chunk.iter().map(|r| word(&r[4..])).sum();
            let (dst, tail) = output.split_at_mut(count);
            output = tail;
            let count = chunk.iter().map(|r| word(&r[..4])).sum();
            let (src, rest) = source.split_at(count);
            source = rest;
            threads.push(std::thread::Builder::new().spawn_scoped(
                scope,
                move || -> Result<()> {
                    let mut src = src;
                    let mut dst = dst;
                    for r in chunk {
                        let (frame, tail) = src.split_at(word(&r[..4]));
                        src = tail;
                        let (target, tail) = dst.split_at_mut(word(&r[4..]));
                        dst = tail;
                        // A fresh decoder grows its history on demand instead of
                        // reserving a potentially oversized streaming window on reset.
                        let mut decoder = FrameDecoder::new();
                        let descriptor =
                            *frame.get(4).ok_or(Error::Invalid("short seekable frame"))?;
                        if descriptor & 0x20 != 0 {
                            decoder.set_max_window_size(target.len() as u64)
                        } else {
                            decoder.set_max_window_size(window_size(
                                *frame.get(5).ok_or(Error::Invalid("short seekable frame"))?,
                            ))
                        }
                        let mut stream = StreamingDecoder::new_with_decoder(frame, &mut decoder)
                            .map_err(|_| Error::Invalid("invalid seekable frame"))?;
                        stream.read_exact(target)?;
                        if stream.read(&mut [0])? != 0 || !stream.get_ref().is_empty() {
                            return Err(Error::Invalid("inconsistent zstd seek table"));
                        }
                        verify_frame(&decoder, descriptor, target.len())?;
                    }
                    Ok(())
                },
            )?);
        }
        let mut result = Ok(());
        for task in threads {
            result = result.and(
                task.join()
                    .unwrap_or(Err(Error::Invalid("invalid compressed stream"))),
            );
        }
        result
    });
    Some(result.map(|_| out))
}
