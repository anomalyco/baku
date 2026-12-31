//! One source clock for the bin, conform, inspection, mixing and export.
//! Blobs have no extension. Sniff bytes, and bind derived PCM to exactly
//! the bytes decoded, never to a path, timestamp or mutable media ID.
use crate::{
    Project,
    cache::{self, Payload},
    resample,
    sound::{self, Wave},
    time::SAMPLE_RATE,
};
use anyhow::{Context, Result, bail, ensure};
use ba_data_abi::frames::{key, sha256};
use hound::WavReader;
use std::{
    fs::File,
    io::{BufRead, BufReader, Cursor, Read, Seek},
    path::Path,
};
use symphonia::core::{
    codecs::audio::{AudioDecoderOptions, well_known::*},
    formats::{TrackType, probe::Hint},
    io::MediaSourceStream,
};

pub(crate) fn validate(rate: u32, channels: usize) -> Result<()> {
    ensure!(
        (8_000..=192_000).contains(&rate),
        "unsupported audio rate {rate} Hz (expected 8000..192000)"
    );
    ensure!(
        (1..=2).contains(&channels),
        "expected mono or stereo audio, got {channels} channels"
    );
    Ok(())
}

fn native<R: BufRead + Seek>(input: &mut R) -> Result<Option<WavReader<&mut R>>> {
    if input.fill_buf()?.starts_with(b"RIFF") {
        let wav = WavReader::new(input).context("invalid WAV header")?;
        if wav.spec().sample_rate == SAMPLE_RATE {
            return Ok(Some(wav));
        }
    }
    Ok(None)
}

// Preserve header-only registration and sparse, streaming inspection for
// native WAVs. Neither needs a second file-sized buffer or a cache write.
pub(crate) fn length(p: &Project, file: &Path, hash: &str) -> Result<u64> {
    let mut input = BufReader::new(File::open(file)?);
    if let Some(wav) = native(&mut input)? {
        return Ok(sound::wav_header(wav)?.2 as u64);
    }
    Ok((pinned(p, file, hash)?.len() / 2) as u64)
}

fn charge(p: Option<&Project>, frames: usize) -> Result<()> {
    use std::sync::atomic::Ordering::Relaxed;
    if let Some(p) = p
        && let Some(budget) = &p.meter_budget
    {
        ensure!(
            budget
                .try_update(Relaxed, Relaxed, |n| n.checked_sub(frames))
                .is_ok(),
            "meter decode budget exceeded"
        );
    }
    Ok(())
}

pub fn decode_audio_48k_stereo(path: &Path) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    Ok(decode(None, &bytes)?.pcm)
}

pub(crate) fn inspect(p: &Project, file: &Path) -> Result<Wave> {
    if p.meter_budget.is_some() {
        return decode(Some(p), &p.read_local(file, usize::MAX)?);
    }
    let mut input = BufReader::new(File::open(file)?);
    if let Some(wav) = native(&mut input)? {
        return sound::decode_with_channels(wav);
    }
    input.rewind()?;
    let mut bytes = Vec::new();
    input.read_to_end(&mut bytes)?;
    normalized(p, &bytes, &sha256(&bytes))
}

pub(crate) fn pinned(p: &Project, file: &Path, hash: &str) -> Result<Vec<f32>> {
    let bytes = p.read_local(file, usize::MAX)?;
    ensure!(sha256(&bytes) == hash, "changed audio: {}", file.display());
    if p.meter_budget.is_some() {
        return Ok(decode(Some(p), &bytes)?.pcm);
    }
    if let Some(wav) = native(&mut Cursor::new(&bytes))? {
        return Ok(sound::decode_with_channels(wav)?.pcm);
    }
    Ok(normalized(p, &bytes, hash)?.pcm)
}

impl Payload for Wave {
    fn pack(&self) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(64 + self.pcm.len() * 4);
        cache::append(
            &mut out,
            &serde_json::to_vec(&(self.rate, self.channels, &self.codec))?,
        )?;
        for s in &self.pcm {
            out.extend(s.to_le_bytes());
        }
        Ok(out)
    }

    fn unpack(mut data: &[u8]) -> Result<Self> {
        let (rate, channels, codec) = serde_json::from_slice(cache::take(&mut data)?)?;
        validate(rate, channels)?;
        ensure!(
            !data.is_empty() && data.len().is_multiple_of(8),
            "truncated cached audio"
        );
        let pcm = data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        Ok(Self {
            rate,
            channels,
            codec,
            pcm,
            support: 0..data.len() / 8,
        })
    }
}

fn normalized(p: &Project, bytes: &[u8], hash: &str) -> Result<Wave> {
    let id = key("audio:stereo48:v1", &hash)?;
    p.local(p.state.join("objects").join(&id))?;
    Ok(cache::cached(&p.state, &id, || decode(Some(p), bytes))?.value)
}

fn decode(p: Option<&Project>, bytes: &[u8]) -> Result<Wave> {
    let mut wave = if bytes.starts_with(b"RIFF") {
        let wav = WavReader::new(Cursor::new(bytes))?;
        charge(p, wav.duration() as usize)?;
        sound::decode_with_channels(wav)?
    } else {
        compressed(p, bytes).context(
            "invalid or unsupported audio (expected WAV, MP3, AAC/M4A, FLAC or Ogg Vorbis)",
        )?
    };
    if wave.rate != SAMPLE_RATE {
        charge(
            p,
            (wave.pcm.len() / 2 * SAMPLE_RATE as usize).div_ceil(wave.rate as usize),
        )?;
        wave.pcm = resample::stereo(&wave.pcm, wave.rate)?;
    }
    wave.support = 0..wave.pcm.len() / 2;
    Ok(wave)
}

// A streaming Ogg reader may skip broken pages or accept EOF before EOS.
// On disk require whole, checksummed pages and an explicit end marker.
fn check_ogg(mut bytes: &[u8]) -> Result<()> {
    use symphonia::core::{checksum::Crc32, io::Monitor};
    let mut ended = false;
    while !bytes.is_empty() {
        let header = bytes.get(..27).context("truncated Ogg header")?;
        ensure!(header.starts_with(b"OggS"), "invalid Ogg page");
        let table_end = 27 + usize::from(header[26]);
        let lacing = bytes.get(27..table_end).context("truncated Ogg lacing")?;
        let size = table_end + lacing.iter().map(|&x| usize::from(x)).sum::<usize>();
        let (page, rest) = bytes.split_at_checked(size).context("truncated Ogg page")?;
        let mut crc = Crc32::new(0);
        crc.process_buf_bytes(&page[..22]);
        crc.process_buf_bytes(&[0; 4]);
        crc.process_buf_bytes(&page[26..]);
        ensure!(
            crc.crc().to_le_bytes() == header[22..26],
            "damaged Ogg page"
        );
        ended = header[5] & 4 != 0;
        bytes = rest;
    }
    ensure!(ended, "missing Ogg end marker");
    Ok(())
}

fn compressed(p: Option<&Project>, bytes: &[u8]) -> Result<Wave> {
    if bytes.starts_with(b"OggS") {
        check_ogg(bytes)?;
    }
    let m4a = bytes.get(4..8) == Some(b"ftyp");
    let stream = MediaSourceStream::new(Box::new(Cursor::new(bytes)), Default::default());
    let mut format = symphonia::default::get_probe().probe(
        &Hint::new(),
        stream,
        Default::default(),
        Default::default(),
    )?;
    let track = format
        .default_track(TrackType::Audio)
        .context("no audio track")?;
    let params = track
        .codec_params
        .as_ref()
        .and_then(|c| c.audio())
        .context("missing audio parameters")?;
    let codec = match params.codec {
        CODEC_ID_MP3 => "mp3",
        CODEC_ID_AAC => "aac",
        CODEC_ID_FLAC => "flac",
        CODEC_ID_VORBIS => "vorbis",
        _ => bail!("unsupported audio codec"),
    };
    let id = track.id;
    // ADTS and untagged MP3 frame counts are estimates, not bounds.
    let expected = match params.codec {
        CODEC_ID_FLAC => track.num_frames,
        CODEC_ID_MP3 if track.delay.is_some() => track.num_frames,
        CODEC_ID_AAC if m4a => track.num_frames,
        _ => None,
    };
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(params, &AudioDecoderOptions::default().verify(true))?;
    // Bound reservations from untrusted container metadata.
    let mut pcm = Vec::with_capacity(2 * expected.unwrap_or_default().min(8_000_000) as usize);
    let mut samples = Vec::<f32>::new();
    let mut spec = None;
    let mut last = None;
    while let Some(packet) = format.next_packet().context("damaged audio packet")? {
        if packet.track_id != id {
            continue;
        }
        let buf = decoder
            .decode(&packet)
            .with_context(|| format!("corrupt {codec} packet"))?;
        let rate = buf.spec().rate();
        let channels = buf.spec().channels().count();
        validate(rate, channels)?;
        ensure!(
            *spec.get_or_insert((rate, channels)) == (rate, channels),
            "audio format changed mid-stream"
        );
        charge(p, buf.samples_interleaved() / channels)?;
        if channels == 1 {
            samples.resize(buf.samples_interleaved(), 0.);
            buf.copy_to_slice_interleaved(&mut samples);
            pcm.extend(samples.iter().flat_map(|&s| [s; 2]));
        } else {
            let start = pcm.len();
            pcm.resize(start + buf.samples_interleaved(), 0.);
            buf.copy_to_slice_interleaved(&mut pcm[start..]);
        }
        if !m4a && matches!(codec, "mp3" | "aac") {
            last = Some(packet.data);
        }
    }
    let (rate, channels) = spec.context("no audio packets")?;
    ensure!(
        !pcm.is_empty() && pcm.iter().all(|x| x.is_finite()),
        "empty or invalid decoded audio"
    );
    ensure!(
        decoder.finalize().verify_ok != Some(false),
        "audio checksum mismatch"
    );
    if let Some(n) = expected.filter(|&n| n > 0) {
        ensure!(pcm.len() as u64 / 2 >= n, "truncated {codec} audio");
        pcm.truncate(usize::try_from(n)? * 2);
    }
    if m4a && let Some((start, len)) = crate::mp4::audio_edit(bytes, id, rate)? {
        ensure!(start < pcm.len() / 2 && len > 0, "empty M4A edit");
        pcm.drain(..2 * start);
        pcm.truncate(len.saturating_mul(2));
    }
    // MPEG readers treat an EOF in the last frame as a normal stream end.
    if let Some(frame) = last {
        let tail = bytes.len().saturating_sub(128);
        let audio = if bytes.len() >= 128 && bytes[tail..].starts_with(b"TAG") {
            &bytes[..tail]
        } else {
            bytes
        };
        ensure!(
            audio.ends_with(&frame),
            "truncated {codec} frame or unexpected trailing data"
        );
    }
    Ok(Wave {
        rate,
        channels,
        codec: codec.into(),
        support: 0..pcm.len() / 2,
        pcm,
    })
}
