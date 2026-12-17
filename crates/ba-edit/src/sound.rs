//! Sound has its own dependency clock: fixed 500 ms PCM blocks with exact
//! envelope checkpoints; one continuous, reusable AAC print after mastering.
use crate::{
    Project, Timeline,
    cache::{self, Payload},
    codec::{self, Packets},
    master::{self, Calibration},
    meter::Meter,
    mix::{self, MixState, Stem},
};
use anyhow::{Context, Result, bail, ensure};
use ba_frames::{key, sha256};
use hound::{SampleFormat, WavReader};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    io::{Read, Seek, SeekFrom},
    ops::Range,
};

pub(crate) const BLOCK: usize = 24_000;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SoundProof {
    pub mastering: crate::Mastering,
    pub samples: u64,
    pub meter: Meter,
    pub max_duck_db: f32,
    pub reduction_db: f64,
    #[serde(default)]
    pub master_gain_db: Option<f64>,
    #[serde(default)]
    pub duck_events: u64,
    #[serde(default)]
    pub(crate) calibration: Calibration,
    pub blocks: Vec<String>,
    pub pcm_keys: Vec<String>,
    pub aac: String,
}

pub(crate) struct Sound {
    pub proof: SoundProof,
    pub pcm: Vec<f32>,
    pub audio: Packets,
    pub remixed: Vec<[u64; 2]>,
    pub encoded: bool,
    pub artifacts: Vec<(String, String)>,
}

type Checkpoint = BTreeMap<String, u64>;
fn checkpoint(state: &MixState) -> Checkpoint {
    state
        .duck
        .iter()
        .map(|(id, v)| (id.clone(), v.to_bits()))
        .collect()
}

#[derive(Default, Serialize, Deserialize)]
struct Envelope {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    master: Option<crate::dsp::Chain>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    fx: BTreeMap<String, crate::dsp::Chain>,
    detectors: BTreeMap<String, mix::Detector>,
    events: u64,
}

// The original two-element header remains readable and unchanged for
// blocks with no detector history or range starts.
#[derive(Deserialize)]
struct Header(u32, Checkpoint, #[serde(default)] Option<Envelope>);

#[derive(Default)]
struct Block {
    samples: Vec<f32>,
    duck: f32,
    state: Checkpoint,
    envelope: Option<Envelope>,
}

impl Block {
    // Auxiliary event/hold history affects the cache key of the *next*
    // block, not the audio print. Keep the original PCM digest for old
    // proofs, playback and AAC keys even after adding this metadata.
    fn print_digest(&self, digest: String) -> Result<String> {
        if self.envelope.is_none() {
            return Ok(digest);
        }
        Ok(sha256(&self.payload(None)?))
    }

    fn payload(&self, envelope: Option<&Envelope>) -> Result<Vec<u8>> {
        let mut data = Vec::with_capacity(self.samples.len() * 4 + 128);
        let depth = self.duck.to_bits();
        let header = match envelope {
            Some(e) => serde_json::to_vec(&(depth, &self.state, e))?,
            None => serde_json::to_vec(&(depth, &self.state))?,
        };
        cache::append(&mut data, &header)?;
        for s in &self.samples {
            data.extend(s.to_le_bytes());
        }
        Ok(data)
    }
}

impl Payload for Block {
    fn pack(&self) -> Result<Vec<u8>> {
        self.payload(self.envelope.as_ref())
    }

    fn unpack(mut data: &[u8]) -> Result<Self> {
        let Header(depth, state, envelope) = serde_json::from_slice(cache::take(&mut data)?)?;
        ensure!(data.len().is_multiple_of(8), "truncated stereo block");
        let samples = data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        Ok(Self {
            samples,
            duck: f32::from_bits(depth),
            envelope,
            state,
        })
    }
}

fn stem_path(project: &Project, s: &Stem) -> Result<std::path::PathBuf> {
    ensure!(
        !s.source.contains(['\\', ':', '\0'])
            && s.source
                .split('/')
                .all(|part| !matches!(part, "" | "." | "..")),
        "expected a project-relative stem"
    );
    project.local(project.root.join(&s.source))
}

pub(crate) fn wave(project: &Project, s: &Stem) -> Result<Vec<f32>> {
    crate::ingest::pinned(project, &stem_path(project, s)?, &s.sha256)
}

#[cfg(test)]
fn decode_wave(bytes: &[u8]) -> Result<Vec<f32>> {
    Ok(decode_with_channels(WavReader::new(std::io::Cursor::new(bytes))?)?.pcm)
}

pub(crate) struct Wave {
    pub rate: u32,
    pub codec: String,
    pub pcm: Vec<f32>,
    pub channels: usize,
    // Frame range outside of which every sample is digital zero.
    pub support: Range<usize>,
}

pub(crate) fn wav_header<R: Read + Seek>(
    wav: WavReader<R>,
) -> Result<(R, hound::WavSpec, usize, usize)> {
    let spec = wav.spec();
    crate::ingest::validate(spec.sample_rate, usize::from(spec.channels))?;
    let channels = usize::from(spec.channels);
    let frames = wav.duration() as usize;
    ensure!(frames > 0, "invalid PCM");
    let mut reader = wav.into_inner();
    let start = reader.seek(SeekFrom::Current(-4))? + 4;
    let mut size = [0; 4];
    reader.read_exact(&mut size)?;
    let len = u32::from_le_bytes(size) as usize;
    ensure!(
        reader.seek(SeekFrom::End(0))? >= start + len as u64,
        "truncated WAV data"
    );
    reader.seek(SeekFrom::Start(start))?;
    let stride = len / frames;
    let width = stride / channels;
    ensure!(
        matches!(
            (spec.sample_format, spec.bits_per_sample, width),
            (SampleFormat::Float, 32, 4)
                | (SampleFormat::Int, 16, 2)
                | (SampleFormat::Int, 24, 3 | 4)
                | (SampleFormat::Int, 32, 4)
        ),
        "unsupported WAV depth; expected PCM16/24/32 or float32"
    );
    Ok((reader, spec, frames, width))
}

pub(crate) fn decode_with_channels(wav: WavReader<impl Read + Seek>) -> Result<Wave> {
    let (mut reader, spec, frames, width) = wav_header(wav)?;
    let channels = usize::from(spec.channels);
    let stride = channels * width;
    let mut pcm = vec![0.; frames * 2];
    // Keep the complete record clock, but never materialize another
    // file-sized byte buffer or fault in PCM pages for digital silence.
    let mut buf = vec![0; stride * 8192];
    let mut support = frames..0;
    for start in (0..frames).step_by(8192) {
        let end = (start + 8192).min(frames);
        let src = &mut buf[..(end - start) * stride];
        reader.read_exact(src)?;
        if src.iter().fold(0u8, |acc, b| acc | b) == 0 {
            continue;
        }
        support.start = support.start.min(start);
        support.end = end;
        decode_chunk(
            src,
            &mut pcm[2 * start..2 * end],
            channels,
            spec.sample_format,
            spec.bits_per_sample,
            width,
        )?;
    }
    if support.is_empty() {
        support = 0..0;
    }
    Ok(Wave {
        rate: spec.sample_rate,
        codec: if spec.sample_format == SampleFormat::Float {
            "pcm_f32le".into()
        } else {
            format!("pcm_s{}le", spec.bits_per_sample)
        },
        pcm,
        channels,
        support,
    })
}

fn decode_chunk(
    src: &[u8],
    dest: &mut [f32],
    channels: usize,
    format: SampleFormat,
    bits: u16,
    width: usize,
) -> Result<()> {
    fn convert<const N: usize>(
        src: &[u8],
        dest: &mut [f32],
        channels: usize,
        decode: impl Fn([u8; N]) -> f32,
    ) {
        let samples = src.as_chunks::<N>().0;
        if channels == 2 {
            for (out, &s) in dest.iter_mut().zip(samples) {
                *out = decode(s);
            }
        } else {
            for (out, &s) in dest.as_chunks_mut::<2>().0.iter_mut().zip(samples) {
                *out = [decode(s); 2];
            }
        }
    }
    let i24 = |[a, b, c]: [u8; 3]| i32::from_le_bytes([0, a, b, c]) as f32 / 2147483648.;
    match (format, bits, width) {
        (SampleFormat::Float, 32, 4) => {
            convert(src, dest, channels, f32::from_le_bytes);
            ensure!(dest.iter().all(|v| v.is_finite()), "invalid PCM");
        }
        (SampleFormat::Int, 16, 2) => convert(src, dest, channels, |s| {
            i16::from_le_bytes(s) as f32 / 32768.
        }),
        (SampleFormat::Int, 24, 3) => convert(src, dest, channels, i24),
        (SampleFormat::Int, 24, 4) => convert(src, dest, channels, |[a, b, c, _]| i24([a, b, c])),
        (SampleFormat::Int, 32, 4) => convert(src, dest, channels, |s| {
            i32::from_le_bytes(s) as f32 / 2147483648.
        }),
        _ => bail!("unsupported WAV depth; expected PCM16/24/32 or float32"),
    }
    Ok(())
}

// Cache the calibration-independent print. Keep the end checkpoint with
// each block so a partial eviction can resume below a warm prefix, even
// when the STFT has read into the next block.
fn master_inserts(
    project: &Project,
    pcm: &mut [f32],
    blocks: &[String],
    fx: &[crate::dsp::Fx],
    artifacts: &mut Vec<(String, String)>,
) -> Result<()> {
    let recipe = key("master-inserts:v2", &(blocks, fx))?;
    let mut chain = crate::dsp::Chain::default();
    let frames = pcm.as_chunks_mut::<2>().0;
    for (i, start) in (0..frames.len()).step_by(BLOCK).enumerate() {
        let id = key("master-insert-block:v1", &(&recipe, i))?;
        let rest = &mut frames[start..];
        let len = BLOCK.min(rest.len());
        let cached = cache::audio(project, &id, || {
            let result = chain.render(fx, len, |offset| {
                rest.get(offset).map(|pair| pair.map(f64::from))
            })?;
            Ok(Block {
                samples: result.into_iter().flatten().map(|x| x as f32).collect(),
                envelope: Some(Envelope {
                    master: Some(std::mem::take(&mut chain)),
                    ..Default::default()
                }),
                ..Default::default()
            })
        })?;
        artifacts.push((id, cached.digest));
        let block = cached.value;
        ensure!(
            block.samples.len() == len * 2,
            "invalid master insert block length"
        );
        chain = block
            .envelope
            .and_then(|e| e.master)
            .context("missing master insert checkpoint")?;
        rest[..len]
            .as_flattened_mut()
            .copy_from_slice(&block.samples);
    }
    Ok(())
}

pub(crate) fn check_inputs(
    project: &Project,
    t: &Timeline,
    n: usize,
    versions: &ba_frames::Versions,
) -> Result<()> {
    let mut checked = BTreeSet::new();
    let stems: Vec<_> = t
        .stems
        .iter()
        .filter(|s| mix::active(s, 0, n) && checked.insert((&s.source, &s.sha256)))
        .collect();
    crate::parallel::map(stems.len(), crate::parallel::workers(0), |i| {
        let s = stems[i];
        let path = stem_path(project, s)?;
        versions.verify(&path, &s.sha256, || {
            project.with_file(&path, u64::MAX, |input| {
                use sha2::{Digest, Sha256};
                let mut hash = Sha256::new();
                std::io::copy(input, &mut hash)?;
                ensure!(
                    format!("{:x}", hash.finalize()) == s.sha256,
                    "changed stem: {}",
                    s.id
                );
                Ok(())
            })
        })
    })?;
    Ok(())
}

struct Mixdown {
    pcm: Vec<f32>,
    blocks: Vec<String>,
    pcm_keys: Vec<String>,
    remixed: Vec<[u64; 2]>,
    depth: f32,
    duck_events: u64,
    artifacts: Vec<(String, String)>,
    print: master::Print,
}

pub(crate) fn master_pcm(
    project: &Project,
    t: &Timeline,
    calibration: Calibration,
) -> Result<Vec<f32>> {
    Ok(mixdown(project, t, calibration)?.pcm)
}

fn mixdown(project: &Project, t: &Timeline, calibration: Calibration) -> Result<Mixdown> {
    let n = usize::try_from(t.samples()?)?;
    let mut media = BTreeMap::new();
    let mut state = MixState::default();
    let mut pcm = Vec::with_capacity(n * 2);
    let mut blocks = Vec::new();
    let mut pcm_keys = Vec::new();
    let mut remixed = Vec::new();
    let mut depth = 0f32;
    let mut duck_events = 0;
    let mut artifacts = Vec::new();
    check_inputs(project, t, n, &ba_frames::Versions::default())?;
    for start in (0..n).step_by(BLOCK) {
        let len = BLOCK.min(n - start);
        let start = start as u64;
        let mut active: Vec<_> = t
            .stems
            .iter()
            .filter(|s| mix::active(s, start, len))
            .collect();
        active.sort_by_key(|s| &s.id);
        state.retain(&active);
        let id = if active.iter().any(|s| !s.fx.is_empty()) {
            // A picture edit can expose new samples ahead of a denoiser,
            // even if this block's duration and active cues didn't change.
            let edge = active
                .iter()
                .any(|s| s.fx.iter().any(crate::dsp::Fx::looks_ahead))
                .then(|| n.min(start as usize + len + crate::dsp::LOOKAHEAD));
            key(
                "pcm48.stereo:fx3",
                &(
                    start,
                    len,
                    edge,
                    &active,
                    checkpoint(&state),
                    &state.detectors,
                    &state.fx,
                ),
            )?
        } else if active.iter().any(|s| s.duck.is_some()) {
            key(
                "pcm48.stereo:v3",
                &(start, len, &active, checkpoint(&state), &state.detectors),
            )?
        } else {
            key(
                "pcm48.stereo:v2",
                &(start, len, &active, checkpoint(&state)),
            )?
        };
        let block = cache::audio(project, &id, || {
            // Decode each new source once, only on a block miss. Keep
            // concurrent file-sized decoder scratch bounded.
            let mut seen = BTreeSet::new();
            let missing: Vec<_> = active
                .iter()
                .copied()
                .filter(|s| !media.contains_key(&s.sha256) && seen.insert(&s.sha256))
                .collect();
            if !missing.is_empty() {
                let width = if missing.len() == 1 {
                    1
                } else {
                    crate::parallel::workers(0).min(4)
                };
                media.extend(crate::parallel::map(missing.len(), width, |i| {
                    let s = missing[i];
                    Ok((s.sha256.clone(), wave(project, s)?))
                })?);
            }
            for s in active {
                ensure!(
                    s.source_in + s.samples <= media[&s.sha256].len() as u64 / 2,
                    "not enough source samples for {}",
                    s.id
                );
            }
            let b = mix::mix_with(
                &t.stems,
                |s| media.get(&s.sha256).map(Vec::as_slice),
                start,
                len,
                n as u64,
                &mut state,
            )?;
            Ok(Block {
                samples: b.pcm,
                duck: b.max_duck_db,
                envelope: (!state.fx.is_empty()
                    || !state.detectors.is_empty()
                    || b.duck_events > 0)
                    .then(|| Envelope {
                        master: None,
                        fx: std::mem::take(&mut state.fx),
                        events: b.duck_events,
                        detectors: std::mem::take(&mut state.detectors),
                    }),
                state: checkpoint(&state),
            })
        })?;
        ensure!(
            block.value.samples.len() == len * 2,
            "invalid cached sample count"
        );
        if !block.hit {
            remixed.push([start, start + len as u64]);
        }
        artifacts.push((id.clone(), block.digest.clone()));
        blocks.push(block.value.print_digest(block.digest)?);
        let envelope = block.value.envelope.unwrap_or_default();
        state.detectors = envelope.detectors;
        state.fx = envelope.fx;
        duck_events += envelope.events;
        depth = depth.max(block.value.duck);
        pcm.extend(block.value.samples);
        pcm_keys.push(id);
        state.duck = block
            .value
            .state
            .into_iter()
            .map(|(k, x)| (k, f64::from_bits(x)))
            .collect();
    }
    if !t.mastering.fx.is_empty() {
        master_inserts(project, &mut pcm, &blocks, &t.mastering.fx, &mut artifacts)?;
    }
    let print = master::process(&mut pcm, &t.mastering, calibration)?;
    Ok(Mixdown {
        pcm,
        blocks,
        pcm_keys,
        remixed,
        depth,
        duck_events,
        artifacts,
        print,
    })
}

pub(crate) fn render(project: &Project, t: &Timeline, calibration: Calibration) -> Result<Sound> {
    let Mixdown {
        pcm,
        mut blocks,
        mut pcm_keys,
        remixed,
        depth,
        duck_events,
        mut artifacts,
        print,
    } = mixdown(project, t, calibration)?;
    let n = pcm.len() / 2;
    // A time-varying gain cannot be reconstructed by multiplying a seek
    // range by a scalar. Pin the actual mastered blocks for random reads.
    if t.mastering.limiter() || !t.mastering.fx.is_empty() {
        let domain = if t.mastering.fx.is_empty() {
            "master48:v1"
        } else {
            "master48:fx3"
        };
        let recipe = key(domain, &(&blocks, &t.mastering, calibration))?;
        for (i, samples) in pcm.chunks(2 * BLOCK).enumerate() {
            let id = key("master-block:v1", &(&recipe, i))?;
            let block = cache::audio(project, &id, || {
                Ok(Block {
                    samples: samples.to_vec(),
                    ..Default::default()
                })
            })?;
            artifacts.push((id.clone(), block.digest.clone()));
            blocks[i] = block.digest;
            pcm_keys[i] = id;
        }
    }
    let [n_gain, d_gain] = t.mastering.gain_ratio;
    let master = n_gain as f32 / d_gain as f32;
    let reduction_db = print.reduction_db;
    let print_key = (
        codec::identity()?,
        n,
        &blocks,
        master.to_bits(),
        reduction_db.to_bits(),
    );
    let mut inserts: Vec<_> = t
        .stems
        .iter()
        .filter(|s| !s.fx.is_empty() && mix::active(s, 0, n))
        .map(|s| (&s.id, &s.fx))
        .collect();
    inserts.sort_unstable_by_key(|(id, _)| *id);
    // Legacy digests may describe untrimmed samples, while master FX
    // digests always describe the final PCM. Never share those namespaces.
    let id = if inserts.is_empty() && t.mastering.fx.is_empty() {
        key("aac-lc.192k:v1", &print_key)?
    } else {
        key(
            "aac-lc.192k:fx3",
            &(print_key, &t.mastering, calibration, inserts),
        )?
    };
    let aac = cache::audio(project, &id, || codec::audio(&pcm))?;
    artifacts.push((id, aac.digest.clone()));
    let proof = SoundProof {
        mastering: t.mastering.clone(),
        samples: n as u64,
        meter: print.meter,
        master_gain_db: print.gain_db,
        calibration,
        duck_events,
        max_duck_db: depth,
        reduction_db,
        blocks,
        pcm_keys,
        aac: aac.digest,
    };
    Ok(Sound {
        proof,
        pcm,
        audio: aac.value,
        remixed,
        encoded: !aac.hit,
        artifacts,
    })
}

/// Snapshot-pinned stereo playback source. Pull small ranges on the host's
/// decode worker, then advance `time::Playback` from the device callback.
/// Seeking reads only intersecting blocks; obsolete edits can finish playing.
pub struct AudioSource {
    pub revision: u64,
    pub samples: u64,
    pub(crate) root: std::path::PathBuf,
    pub(crate) proof: SoundProof,
}

impl AudioSource {
    pub fn read(&self, start: u64, len: usize) -> Result<Vec<f32>> {
        let end = start.checked_add(len as u64).context("sample overflow")?;
        ensure!(
            end <= self.samples && len <= 480_000,
            "audio range outside cut or over ten seconds"
        );
        let mut dst = Vec::with_capacity(len * 2);
        let mut pos = start as usize;
        let gain = 10f64.powf(-self.proof.reduction_db / 20.0) as f32;
        let [n, d] = self.proof.mastering.gain_ratio;
        let master = n as f32 / d as f32;
        while pos < end as usize {
            let i = pos / BLOCK;
            let id = self.proof.pcm_keys.get(i).context("missing block key")?;
            let b =
                cache::cached::<Block>(&self.root, id, || bail!("missing PCM block {i}; rebuild"))?;
            ensure!(
                self.proof.blocks.get(i) == Some(&b.value.print_digest(b.digest)?),
                "PCM block mismatch"
            );
            let from = pos % BLOCK;
            let count = (end as usize - pos).min(BLOCK - from);
            let data = b
                .value
                .samples
                .get(from * 2..(from + count) * 2)
                .context("short PCM block")?;
            if self.proof.mastering.limiter() || !self.proof.mastering.fx.is_empty() {
                dst.extend_from_slice(data);
            } else {
                dst.extend(data.iter().map(|s| s * master * gain));
            }
            pos += count;
        }
        Ok(dst)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn fixture(
        root: &std::path::Path,
        samples: usize,
        signal: impl Fn(usize) -> i16,
    ) -> Result<Project> {
        let p = Project::open(root)?;
        let mut wav = hound::WavWriter::create(
            root.join("input.wav"),
            hound::WavSpec {
                channels: 1,
                sample_rate: 48000,
                bits_per_sample: 16,
                sample_format: SampleFormat::Int,
            },
        )?;
        for i in 0..samples {
            wav.write_sample(signal(i))?;
        }
        wav.finalize()?;
        p.init(serde_json::from_value(json!({
            "schema":"baku.edit/1","rate":[24,1],"canvas":[64,64],
            "shots":{"a":{"pick":"v","takes":{"v":{"available":[0,30],"source":{"kind":"solid","rgb":[80,90,100]}}}}},
            "clips":[{"id":"a","shot":"a","at":[0,12]}],
            "stems":[{"id":"vo","source":"input.wav"}],
            "mastering":{"gain_ratio":[1,2]}
        }))?)?;
        Ok(p)
    }

    #[test]
    #[ignore = "requires bundled edit SDK"]
    fn review_raw_and_mastered_blocks_cannot_alias_aac() -> Result<()> {
        let warm = tempfile::tempdir()?;
        let cold = tempfile::tempdir()?;
        let square = |i: usize| {
            if (i / 24).is_multiple_of(2) {
                4096
            } else {
                -4096
            }
        };
        let a = fixture(warm.path(), BLOCK, square)?;
        let b = fixture(cold.path(), BLOCK, square)?;
        let raw = a.build(None)?;
        let ops = json!([{"op":"mastering.set","mastering":{"gain_ratio":[1,2],"fx":[
            {"kind":"compressor","threshold_db":-20,"ratio":1,"attack_ms":1,"release_ms":1,"makeup_db":6.0206}
        ]}}]);
        for p in [&a, &b] {
            p.apply(0, "master", serde_json::from_value(ops.clone())?)?;
        }
        let edited = a.build(None)?;
        let reference = b.build(None)?;
        assert_eq!(raw.sound.blocks, edited.sound.blocks);
        assert_ne!(raw.sound.aac, edited.sound.aac);
        assert_eq!(edited.sound.aac, reference.sound.aac);
        assert_eq!(
            edited.movies[0].qa.decoded_sound.rms_dbfs,
            reference.movies[0].qa.decoded_sound.rms_dbfs
        );
        assert_eq!(a.audio_source(None)?.read(0, 1)?, [0.125; 2]);
        Ok(())
    }

    #[test]
    #[ignore = "requires bundled edit SDK"]
    fn review_parameter_only_insert_edit_invalidates_aac() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let p = fixture(dir.path(), BLOCK, |_| 4096)?;
        let mut t = p.snapshot()?;
        for floor in [-24, -36] {
            t.stems[0].fx =
                serde_json::from_value(json!([{"kind":"denoise","strength":0,"floor_db":floor}]))?;
            assert!(render(&p, &t, Calibration::default())?.encoded);
            assert!(!render(&p, &t, Calibration::default())?.encoded);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires bundled edit SDK"]
    fn review_master_fx_runs_once_across_calibration_retries() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let p = fixture(dir.path(), BLOCK * 2, |i| {
            if i % 48 < 24 { 4096 } else { -4096 }
        })?;
        let mut t = p.snapshot()?;
        t.clips[0].at[1] = 24;
        t.mastering =
            serde_json::from_value(json!({"true_peak_dbtp":-1.5,"fx":[{"kind":"denoise"}]}))?;
        let mut cal = Calibration::default();
        crate::dsp::RENDERS.set(0);
        let mut meter = render(&p, &t, cal)?.proof.meter;
        let calls = crate::dsp::RENDERS.get();
        assert!(calls > 0);
        meter.true_peak_dbtp = Some(0.);
        assert!(cal.adjust(&meter, &t.mastering)?);
        render(&p, &t, cal)?;
        assert_eq!(crate::dsp::RENDERS.get(), calls);
        Ok(())
    }

    #[test]
    #[ignore = "requires bundled edit SDK"]
    fn review_picture_end_bounds_lookahead_and_invalidates_padding() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let p = fixture(dir.path(), 24401, |i| {
            if i == 24000 || i == 24400 { 16384 } else { 0 }
        })?;
        p.apply(0,"fx",serde_json::from_value(json!([{"op":"stem.set","stem":{"id":"vo","source":"input.wav","fx":[{"kind":"denoise","strength":1}]}}]))?)?;
        let mut t = p.snapshot()?;
        let short = render(&p, &t, Calibration::default())?;
        assert!(short.pcm.iter().all(|x| *x == 0.));
        let path = dir.path().join("out");
        p.export_take(&path, None)?;
        let mut wav = WavReader::open(path.join("stem-0.wav"))?;
        assert!(wav.samples::<i32>().all(|x| x.unwrap() == 0));
        t.clips[0].at[1] = 13;
        let extended = render(&p, &t, Calibration::default())?;
        assert_ne!(short.proof.pcm_keys[0], extended.proof.pcm_keys[0]);
        assert!(extended.pcm[48000] > 0.1);
        Ok(())
    }
}

#[cfg(test)]
mod pcm_tests {
    use super::*;
    use hound::{WavSpec, WavSpecEx, WavWriter};

    fn encoded(bits: u16, width: u16, channels: u16, float: bool) -> Result<Vec<u8>> {
        let spec = WavSpecEx {
            spec: WavSpec {
                channels,
                sample_rate: 48_000,
                bits_per_sample: bits,
                sample_format: if float {
                    SampleFormat::Float
                } else {
                    SampleFormat::Int
                },
            },
            bytes_per_sample: width,
        };
        let mut bytes = Vec::new();
        let mut writer = WavWriter::new_with_spec_ex(std::io::Cursor::new(&mut bytes), spec)?;
        let max = ((1_i64 << (bits - 1)) - 1) as i32;
        for sample in [-max - 1, -1, 0, 1, max, 0] {
            if float {
                writer.write_sample(sample as f32 / max as f32)?;
            } else {
                writer.write_sample(sample)?;
            }
        }
        writer.finalize()?;
        Ok(bytes)
    }

    #[test]
    fn bulk_decode_matches_hound_and_stops_at_data_end() -> Result<()> {
        for (bits, width, float) in [
            (16, 2, false),
            (24, 3, false),
            (24, 4, false),
            (32, 4, false),
            (32, 4, true),
        ] {
            for channels in [1, 2] {
                let mut bytes = encoded(bits, width, channels, float)?;
                assert!(decode_wave(&bytes[..bytes.len() - 1]).is_err());
                bytes.extend_from_slice(b"JUNK\x04\0\0\0test");
                let mut wav = WavReader::new(&bytes[..])?;
                let samples: Vec<_> = if float {
                    wav.samples::<f32>().collect::<hound::Result<_>>()?
                } else {
                    wav.samples::<i32>()
                        .map(|v| v.map(|v| v as f32 / (1u32 << (bits - 1)) as f32))
                        .collect::<hound::Result<_>>()?
                };
                let expected = if channels == 1 {
                    samples.into_iter().flat_map(|x| [x, x]).collect()
                } else {
                    samples
                };
                assert_eq!(decode_wave(&bytes)?, expected);
            }
        }
        Ok(())
    }

    #[test]
    fn bulk_decode_rejects_partial_frames_and_nonfinite_samples() -> Result<()> {
        let mut wav = encoded(32, 4, 2, true)?;
        let n = wav.len();
        wav[n - 4..].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(decode_wave(&wav).is_err());
        wav[n - 4..].copy_from_slice(&0f32.to_le_bytes());
        for len in [0u32, 20, 22, 28] {
            wav[n - 28..n - 24].copy_from_slice(&len.to_le_bytes());
            assert!(decode_wave(&wav).is_err());
        }
        Ok(())
    }

    #[test]
    fn sparse_analysis_preserves_meter_and_global_timing() -> Result<()> {
        let mut pcm = vec![0.; 480_000];
        for i in 130_000..174_000 {
            pcm[i * 2] = (i as f32 * 0.053).sin() * 0.25;
        }
        let support = 130_000..174_000;
        let full = crate::meter::measure(&pcm)?;
        let sparse = crate::meter::measure_supported(&pcm, support.clone())?;
        assert_eq!(sparse.peak_sample, full.peak_sample);
        assert_eq!(sparse.rms_dbfs, full.rms_dbfs);
        assert_eq!(sparse.true_peak_dbtp, full.true_peak_dbtp);
        assert!((sparse.lufs.unwrap() - full.lufs.unwrap()).abs() < 1e-9);
        let inspect = |range| crate::diagnostics::inspect_supported(&pcm, 2, range);
        let (a, b) = (inspect(0..pcm.len() / 2), inspect(support));
        assert_eq!(a["warnings"], b["warnings"]);
        for (band, value) in a["bands_dbfs"].as_object().unwrap() {
            assert!(
                (value.as_f64().unwrap() - b["bands_dbfs"][band].as_f64().unwrap()).abs() < 1e-6
            );
        }
        Ok(())
    }
}
