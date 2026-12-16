//! Timing and sample index of the MP4 ba-edit writes: one faststart, nonfragmented
//! render.sequence movie with an avc1 or hvc1 picture without B frames and one continuous stereo
//! AAC track at 48 kHz. The movie timescale is 48,000, so an edit list counts samples. Only
//! boxes are read: mdat is seeked over and moov is bounded. This is not a decoder.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde::{Deserialize, Serialize};

/// What the movie's own sample tables and edit lists say.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]

pub struct Timing {
    pub movie_timescale: u32,
    pub video_timescale: u32,
    pub frame_delta: u32,
    pub frames: u32,
    pub keyframes: Vec<u32>,
    pub audio_samples: u64,
    pub priming: u32,
    pub codec: String,
    pub size: [u32; 2],
    pub audio_timescale: u32,
    pub audio_media_samples: u64,
    pub audio_padding: u64,
}

/// Read the timing of the MP4 at path.
pub fn inspect(path: &Path) -> Result<Timing> {
    (|| -> Result<Timing> {
        let mut f = File::open(path)?;
        let (at, size) = layout(&mut f)?;
        parse(&bytes(&mut f, at, to_usize(size)?)?)
    })()
    .with_context(|| format!("reading MP4 timing from {}", path.display()))
}

fn to_usize(n: u64) -> Result<usize> {
    usize::try_from(n).map_err(|_| anyhow!("size overflows"))
}

fn bytes(f: &mut File, at: u64, n: usize) -> Result<Vec<u8>> {
    let mut b = vec![0; n];
    f.seek(SeekFrom::Start(at))?;
    f.read_exact(&mut b)
        .with_context(|| format!("reading {n} bytes at {at}"))?;
    Ok(b)
}

fn arr<const N: usize>(d: &[u8], at: usize) -> Result<[u8; N]> {
    let e = at
        .checked_add(N)
        .ok_or_else(|| anyhow!("offset overflows"))?;
    Ok(d.get(at..e)
        .ok_or_else(|| anyhow!("truncated at {at}"))?
        .try_into()
        .expect("width"))
}

fn be16(d: &[u8], at: usize) -> Result<u16> {
    Ok(u16::from_be_bytes(arr(d, at)?))
}

fn be32(d: &[u8], at: usize) -> Result<u32> {
    Ok(u32::from_be_bytes(arr(d, at)?))
}

fn be64(d: &[u8], at: usize) -> Result<u64> {
    Ok(u64::from_be_bytes(arr(d, at)?))
}

fn num(d: &[u8], at: usize, wide: bool) -> Result<u64> {
    Ok(if wide {
        be64(d, at)?
    } else {
        u64::from(be32(d, at)?)
    })
}

fn name(k: &[u8; 4]) -> String {
    String::from_utf8_lossy(k).into_owned()
}

/// Walk top-level headers: one ftyp first, one moov before one mdat, no fragment.
fn layout(f: &mut File) -> Result<(u64, u64)> {
    let len = f.metadata()?.len();
    let (mut at, mut ftyp, mut moov, mut mdat, mut n) = (0u64, false, None, None, 0);
    while at < len {
        n += 1;
        ensure!(n <= 4096, "too many boxes");
        let h = bytes(f, at, (len - at).min(16) as usize)?;
        ensure!(h.len() >= 8, "truncated box header");
        let (mut size, mut head) = (u64::from(be32(&h, 0)?), 8);
        let kind = <[u8; 4]>::try_from(&h[4..8]).expect("4 bytes");
        if size == 1 {
            ensure!(h.len() >= 16, "truncated box header");
            size = be64(&h, 8)?;
            head = 16;
        } else if size == 0 {
            size = len - at;
        }
        ensure!(size >= head && size <= len - at, "bad box size");
        let span = (at + head, size - head);
        match &kind {
            b"ftyp" => ftyp = at == 0,
            b"moov" => ensure!(moov.replace(span).is_none(), "two moov"),
            b"mdat" => ensure!(mdat.replace(at).is_none(), "two mdat"),
            b"moof" | b"mfra" => bail!("fragmented MP4"),
            b"free" | b"skip" | b"wide" => {}
            _ => bail!("unexpected box"),
        }
        at += size;
    }
    let (p, s) = moov.ok_or_else(|| anyhow!("no moov"))?;
    let m = mdat.ok_or_else(|| anyhow!("no mdat"))?;
    ensure!(ftyp, "no ftyp");
    ensure!(p < m, "not faststart: moov after mdat");
    ensure!(s <= 16 << 20, "moov too large");
    Ok((p, s))
}

/// Child boxes of a bounded payload, with size checks.
fn boxes(d: &[u8]) -> Result<Vec<([u8; 4], &[u8])>> {
    let (mut at, mut out) = (0, Vec::new());
    while at < d.len() {
        let rest = d.len() - at;
        ensure!(rest >= 8, "truncated box header");
        let s = be32(d, at)?;
        let kind = <[u8; 4]>::try_from(&d[at + 4..at + 8]).expect("4 bytes");
        ensure!(s != 1 || rest >= 16, "truncated box header");
        let (size, head) = match s {
            1 => (to_usize(be64(d, at + 8)?)?, 16),
            0 => (rest, 8),
            n if n >= 8 => (n as usize, 8),
            n => bail!("bad box size {n}"),
        };
        ensure!(size >= head && size <= rest, "box runs past its parent");
        out.push((kind, &d[at + head..at + size]));
        at += size;
    }
    Ok(out)
}

fn find<'a>(d: &'a [u8], k: &[u8; 4]) -> Result<Option<&'a [u8]>> {
    Ok(boxes(d)?.into_iter().find(|(x, _)| x == k).map(|(_, p)| p))
}

fn one<'a>(d: &'a [u8], k: &[u8; 4]) -> Result<&'a [u8]> {
    let mut it = boxes(d)?.into_iter().filter(|(x, _)| x == k);
    let p = it.next().ok_or_else(|| anyhow!("missing {}", name(k)))?.1;
    ensure!(it.next().is_none(), "duplicate {}", name(k));
    Ok(p)
}

fn timescale(d: &[u8]) -> Result<(u32, u64)> {
    let v = *d.first().ok_or_else(|| anyhow!("empty box"))?;
    ensure!(v <= 1, "bad version");
    let at = 12 + 8 * v as usize;
    Ok((be32(d, at)?, num(d, at + 4, v == 1)?))
}

fn media_time(d: &[u8], at: usize, wide: bool) -> Result<i64> {
    Ok(if wide {
        be64(d, at)? as i64
    } else {
        i64::from(be32(d, at)? as i32)
    })
}

fn elst(d: &[u8]) -> Result<Vec<(u64, i64, bool)>> {
    let v = *d.first().ok_or_else(|| anyhow!("empty elst"))?;
    ensure!(v <= 1, "bad elst version");
    let n = be32(d, 4)? as usize;
    ensure!(n > 0, "empty edit list");
    let (mut out, w) = (Vec::new(), if v == 1 { 20 } else { 12 });
    for i in 0..n {
        let at = 8 + i * w;
        let dur = num(d, at, v == 1)?;
        let time = media_time(d, at + if v == 1 { 8 } else { 4 }, v == 1)?;
        out.push((
            dur,
            time,
            be16(d, at + w - 4)? == 1 && be16(d, at + w - 2)? == 0,
        ));
    }
    Ok(out)
}

fn stts(d: &[u8]) -> Result<Vec<(u32, u32)>> {
    let n = be32(d, 4)? as usize;
    ensure!(n > 0, "empty stts");
    let mut out = Vec::new();
    for i in 0..n {
        let (a, b) = (be32(d, 8 + 8 * i)?, be32(d, 12 + 8 * i)?);
        ensure!(a > 0 && b > 0, "empty stts entry");
        out.push((a, b));
    }
    Ok(out)
}

fn sum(t: &[(u32, u32)]) -> Result<(u64, u64)> {
    let ticks: u128 = t.iter().map(|&(a, b)| u128::from(a) * u128::from(b)).sum();
    let samples: u128 = t.iter().map(|&(a, _)| u128::from(a)).sum();
    let size = |n: u128| u64::try_from(n).map_err(|_| anyhow!("stts overflows"));
    Ok((size(ticks)?, size(samples)?))
}

fn stss(d: &[u8]) -> Result<Vec<u32>> {
    let n = be32(d, 4)? as usize;
    ensure!(n > 0, "empty stss");
    let mut out = Vec::new();
    for i in 0..n {
        out.push(be32(d, 8 + 4 * i)?);
    }
    Ok(out)
}

enum Entry {
    Video([u8; 4], u32, u32),
    Audio(u16, u32),
}

fn stsd(d: &[u8]) -> Result<Entry> {
    ensure!(be32(d, 0)? == 0 && be32(d, 4)? == 1, "bad stsd");
    let b = boxes(&d[8..])?;
    ensure!(b.len() == 1, "sample entries");
    let (kind, p) = b[0];
    if kind == *b"avc1" || kind == *b"hvc1" {
        ensure!(p.len() >= 28, "short sample entry");
        Ok(Entry::Video(kind, be16(p, 24)? as u32, be16(p, 26)? as u32))
    } else if kind == *b"mp4a" {
        ensure!(p.len() >= 28, "short sample entry");
        Ok(Entry::Audio(be16(p, 16)?, be32(p, 24)? >> 16))
    } else {
        bail!("codec {}", name(&kind))
    }
}

struct Track {
    kind: [u8; 4],
    ts: u32,
    media: u64,
    samples: u64,
    delta: u32,
    constant: bool,
    keys: Option<Vec<u32>>,
    edit: (u64, i64, bool),
    entry: Entry,
}

fn track(d: &[u8]) -> Result<Track> {
    let mdia = one(d, b"mdia")?;
    let stbl = one(one(mdia, b"minf")?, b"stbl")?;
    ensure!(find(stbl, b"ctts")?.is_none(), "B frames");
    let table = stts(one(stbl, b"stts")?)?;
    let (media, samples) = sum(&table)?;
    let slots = be32(one(stbl, b"stsz")?, 8)?;
    ensure!(samples == u64::from(slots), "stts/stsz count");
    let (ts, duration) = timescale(one(mdia, b"mdhd")?)?;
    ensure!(ts > 0 && media == duration, "stts/mdhd duration");
    let mut edits = elst(one(one(d, b"edts")?, b"elst")?)?;
    ensure!(edits.len() == 1, "ambiguous edit list");
    Ok(Track {
        kind: arr(one(mdia, b"hdlr")?, 8)?,
        ts,
        media,
        samples,
        delta: table[0].1,
        constant: table.iter().all(|&(_, x)| x == table[0].1),
        keys: find(stbl, b"stss")?.map(stss).transpose()?,
        edit: edits.remove(0),
        entry: stsd(one(stbl, b"stsd")?)?,
    })
}

// Symphonia 0.6 exposes media time (including encoder priming), not
// presentation time. Apply the selected M4A track's single linear edit.
// stts, when present, is more precise than the movie's often-ms timebase.
pub(crate) fn audio_edit(bytes: &[u8], id: u32, rate: u32) -> Result<Option<(usize, usize)>> {
    let moov = one(bytes, b"moov")?;
    for (kind, track) in boxes(moov)? {
        if kind != *b"trak" {
            continue;
        }
        let header = one(track, b"tkhd")?;
        let version = *header.first().context("empty tkhd")?;
        ensure!(version <= 1, "bad tkhd version");
        if be32(header, 12 + usize::from(version) * 8)? != id {
            continue;
        }
        let Some(edts) = find(track, b"edts")? else {
            return Ok(None);
        };
        let edits = elst(one(edts, b"elst")?)?;
        let &[(duration, start, true)] = edits.as_slice() else {
            bail!("unsupported M4A edit list");
        };
        let movie = timescale(one(moov, b"mvhd")?)?.0;
        let media = timescale(one(one(track, b"mdia")?, b"mdhd")?)?.0;
        ensure!(
            movie > 0 && media > 0 && start >= 0,
            "invalid M4A timebase or edit"
        );
        let frames = |ticks: u64, scale: u32| {
            usize::try_from(
                (u128::from(ticks) * u128::from(rate) + u128::from(scale / 2)) / u128::from(scale),
            )
        };
        return Ok(Some((
            frames(start as u64, media)?,
            frames(duration, movie)?,
        )));
    }
    bail!("missing M4A audio track")
}

fn parse(d: &[u8]) -> Result<Timing> {
    let (mut movie, mut video, mut audio) = (None, None, None);
    for (kind, p) in boxes(d)? {
        if kind == *b"mvhd" {
            ensure!(movie.is_none(), "two mvhd");
            movie = Some(timescale(p)?.0);
        } else if kind == *b"trak" {
            let t = track(p)?;
            let slot = match &t.kind {
                b"vide" => &mut video,
                b"soun" => &mut audio,
                _ => bail!("track {}", name(&t.kind)),
            };
            ensure!(slot.replace(t).is_none(), "two same tracks");
        } else if kind == *b"mvex" {
            bail!("fragmented MP4");
        }
    }
    let mts = movie.ok_or_else(|| anyhow!("no mvhd"))?;
    ensure!(mts == 48_000, "movie timescale");
    let video = video.ok_or_else(|| anyhow!("no video track"))?;
    let audio = audio.ok_or_else(|| anyhow!("no sound track"))?;
    let Entry::Video(kind, width, height) = &video.entry else {
        bail!("video is not avc1/hvc1")
    };
    ensure!(video.edit.1 == 0 && video.edit.2, "video edit");
    ensure!(video.samples > 0, "no video frames");
    ensure!(video.samples <= 4_000_000, "too many frames");
    let frames = video.samples as u32;
    ensure!(video.constant, "variable video frames");
    let expected = to_movie(video.media, mts, video.ts)?;
    ensure!(video.edit.0.abs_diff(expected) <= 1, "video edit duration");
    let keyframes = match &video.keys {
        None => (0..frames).collect(),
        Some(v) => {
            ensure!(v[0] == 1 && v[v.len() - 1] <= frames, "sync range");
            ensure!(v.windows(2).all(|w| w[0] < w[1]), "sync order");
            v.iter().map(|&n| n - 1).collect()
        }
    };
    let codec = name(kind);
    let Entry::Audio(channels, sample_rate) = &audio.entry else {
        bail!("sound is not mp4a")
    };
    ensure!(*channels == 2, "sound is not stereo");
    let hz = *sample_rate == 48_000 && audio.ts == 48_000;
    ensure!(hz, "sound is not 48 kHz");
    ensure!(audio.edit.2 && audio.edit.0 > 0, "sound edit");
    ensure!(audio.edit.1 >= 0, "negative priming");
    let priming = u32::try_from(audio.edit.1).map_err(|_| anyhow!("priming"))?;
    let played = audio.edit.0;
    let needed = u64::from(priming)
        .checked_add(played)
        .ok_or_else(|| anyhow!("sound edit overflows"))?;
    ensure!(audio.media >= needed, "sound edit past media");

    let timing = Timing {
        movie_timescale: mts,
        video_timescale: video.ts,
        frame_delta: video.delta,
        frames,
        keyframes,
        audio_samples: played,
        priming,
        codec,
        size: [*width, *height],
        audio_timescale: audio.ts,
        audio_media_samples: audio.media,
        audio_padding: audio.media - needed,
    };
    Ok(timing)
}

fn to_movie(ticks: u64, movie: u32, media: u32) -> Result<u64> {
    let (n, d) = (u128::from(ticks) * u128::from(movie), u128::from(media));
    u64::try_from((n + d / 2) / d).map_err(|_| anyhow!("duration overflows"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_a_truncated_file() {
        let path = std::env::temp_dir().join(format!("ba-edit-mp4-{}.mp4", std::process::id()));
        std::fs::write(&path, [0u8, 0, 0, 0x20, b'f', b't', b'y', b'p']).unwrap();
        assert!(inspect(&path).is_err());
        let _ = std::fs::remove_file(path);
    }
}
