//! Open picture-clock take bundles. The source index preserves handles and edit decisions.
use crate::{Profile, Project, Timeline, mix, parallel, picture::Cut, plate::write_plate, sound};
use anyhow::{Context, Result, bail, ensure};
use hound::{SampleFormat, WavSpec, WavWriter};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{Seek, SeekFrom, Write},
    path::Path,
};

fn write_take(
    dir: &Path,
    t: &Timeline,
    available: [i32; 2],
    files: &[String],
    events: &[Value],
    audio: &[Value],
) -> Result<()> {
    let bytes = serde_json::to_vec(
        &json!({"schema":"baku.take/1","size":t.canvas,"rate":t.rate,
        "available":available,"frame_origin":available[0],"passes":{"plate":{"files":files}},
        "events":events,"audio":audio}),
    )?;
    fs::write(dir.join("take.json"), bytes)?;
    Ok(())
}

// Let hound spell the same WAVEFORMATEXTENSIBLE header as a sequential
// print. Only the two RIFF lengths depend on duration. Seeking over the
// silence in a *new* file produces the same bytes without writing zeros.
fn header(samples: u64) -> Result<Vec<u8>> {
    let spec = WavSpec {
        channels: 2,
        sample_rate: 48000,
        bits_per_sample: 24,
        sample_format: SampleFormat::Int,
    };
    let mut bytes = Vec::new();
    WavWriter::new(std::io::Cursor::new(&mut bytes), spec)?.finalize()?;
    let data = u32::try_from(samples * 6)?;
    let len = bytes.len();
    ensure!(&bytes[len - 8..len - 4] == b"data", "unexpected WAV header");
    bytes[4..8].copy_from_slice(&(data + len as u32 - 8).to_le_bytes());
    bytes[len - 4..].copy_from_slice(&data.to_le_bytes());
    Ok(bytes)
}

struct Pcm24(Vec<u8>);
impl crate::cache::Payload for Pcm24 {
    fn pack(&self) -> Result<Vec<u8>> {
        Ok(self.0.clone())
    }
    fn unpack(bytes: &[u8]) -> Result<Self> {
        Ok(Self(bytes.to_vec()))
    }
}

struct Strips<'a> {
    n: usize,
    samples: u64,
    selected: Vec<(usize, &'a mix::Stem)>,
    dialogue: Vec<&'a mix::Stem>,
    waves: BTreeMap<&'a String, Vec<f32>>,
    buses: usize,
}

fn pcm24(s: &mix::Stem, v: f64) -> Result<i32> {
    ensure!(
        v.abs() <= 1.,
        "stem {} exceeds PCM24 full scale before mastering",
        s.id
    );
    Ok(((v * 8388608.).round() as i32).min(8388607))
}

pub(crate) fn meter_stems(project: &Project, t: &Timeline, ids: &[String]) -> Result<Vec<Value>> {
    use rayon::prelude::*;
    let Strips {
        n,
        samples,
        mut selected,
        dialogue,
        waves,
        ..
    } = strips(project, t, ids)?;
    let total = usize::try_from(samples)?;
    let media = |s: &mix::Stem| waves.get(&s.sha256).map(Vec::as_slice);
    // As in export, the cue boundary cuts off all inserts. Preserve
    // release and lookahead inside the cue, including silent source tails.
    // Start long, stateful beds first so one score strip cannot become
    // the serial tail. Restore timeline order for the response.
    selected.sort_unstable_by_key(|(_, s)| std::cmp::Reverse(s.samples));
    let mut rows = selected
        .par_iter()
        .map(|&(index, s)| {
            let lo = s.at.max(0) as usize;
            let hi = (s.at as i128 + s.samples as i128).min(n as i128) as usize;
            let mut state = mix::MixState::default();
            let mut levels = crate::meter::Levels::new(total)?;
            levels.silence(lo - (lo / 4800).saturating_sub(5) * 4800)?;
            let mut pcm = Vec::with_capacity(2 * sound::BLOCK.min(hi - lo));
            for pos in (lo..hi).step_by(sound::BLOCK) {
                let len = sound::BLOCK.min(hi - pos);
                let start = pos as u64;
                let keys = if s.duck.is_some() {
                    let order: Vec<_> = std::iter::once(s)
                        .chain(
                            dialogue
                                .iter()
                                .copied()
                                .filter(|d| mix::active(d, start, len)),
                        )
                        .collect();
                    mix::Keys::new(&order, media, start, len)?
                } else {
                    mix::Keys::default()
                };
                let block = mix::Window {
                    start,
                    len,
                    end: n as u64,
                    keys: &keys,
                };
                pcm.clear();
                block.channel(s, &waves[&s.sha256], &mut state, |_, pair| {
                    for v in pair {
                        pcm.push(pcm24(s, v)? as f32 / 8388608.);
                    }
                    Ok(())
                })?;
                levels.push(&pcm, pos, 2)?;
            }
            levels.silence(total.min((hi.div_ceil(4800) + 5) * 4800) - hi)?;
            let active = levels.rms(hi - lo);
            let clipped = levels.clipped;
            let meter = levels.finish(total)?;
            let mut row = meter.report(lo, hi, clipped);
            row["id"] = json!(s.id);
            row["role"] = json!(s.role);
            row["active_samples"] = json!(hi - lo);
            row["active_rms_dbfs"] = json!(active);
            row["timeline_peak_sample"] = json!(meter.peak_sample);
            Ok((index, row))
        })
        .collect::<Result<Vec<_>>>()?;
    rows.sort_unstable_by_key(|(index, _)| *index);
    Ok(rows.into_iter().map(|(_, row)| row).collect())
}

fn strips<'a>(project: &Project, t: &'a Timeline, ids: &[String]) -> Result<Strips<'a>> {
    let n = usize::try_from(t.samples()?)?;
    let mut wanted: BTreeSet<_> = ids.iter().map(String::as_str).collect();
    ensure!(wanted.len() == ids.len(), "duplicate stem selection");
    // Preserve full export numbering when selecting individual stems.
    let active: Vec<_> = t.stems.iter().filter(|s| mix::active(s, 0, n)).collect();
    let selected: Vec<_> = active
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, s)| ids.is_empty() || wanted.remove(s.id.as_str()))
        .collect();
    if let Some(id) = wanted.first() {
        bail!("unknown or inactive stem: {id}");
    }

    let cover = (u128::from(t.end()) * 48_000 * u128::from(t.rate.den)).div_ceil(t.rate.num.into());
    ensure!(
        cover * 6 + 128 <= u32::MAX as u128,
        "stem exceeds RIFF size"
    );
    let samples = cover as u64;

    // A selected bed still hears every requested dry dialogue key, but
    // unrelated cues need neither a decode nor a pass through the inserts.
    let buses: BTreeSet<_> = selected
        .iter()
        .filter_map(|(_, s)| s.duck.as_ref().map(|d| d.key.as_str()))
        .collect();
    let dialogue: Vec<_> = active
        .iter()
        .copied()
        .filter(|s| mix::is_key(s) && (buses.contains("") || buses.contains(s.id.as_str())))
        .collect();

    let mut inputs: BTreeMap<_, _> = BTreeMap::new();
    for s in dialogue.iter().chain(selected.iter().map(|(_, s)| s)) {
        inputs.entry(&s.sha256).or_insert(*s);
    }
    let mut inputs: Vec<_> = inputs.into_values().collect();
    inputs.sort_unstable_by_key(|s| std::cmp::Reverse(s.samples));
    let workers = parallel::workers(0);
    let waves: BTreeMap<_, _> = parallel::map(inputs.len(), workers.min(4), |i| {
        let s = inputs[i];
        Ok((&s.sha256, sound::wave(project, s)?))
    })?
    .into_iter()
    .collect();
    for s in dialogue.iter().chain(selected.iter().map(|(_, s)| s)) {
        ensure!(
            s.source_in + s.samples <= waves[&s.sha256].len() as u64 / 2,
            "short audio: {}",
            s.id
        );
    }
    Ok(Strips {
        n,
        samples,
        selected,
        dialogue,
        waves,
        buses: buses.len(),
    })
}

fn stems(project: &Project, t: &Timeline, dir: &Path, ids: &[String]) -> Result<Vec<Value>> {
    let Strips {
        n,
        samples,
        selected,
        dialogue,
        waves,
        buses,
    } = strips(project, t, ids)?;
    if selected.is_empty() {
        return Ok(vec![]);
    }
    let header = header(samples)?;
    let keys = ba_data_abi::frames::key("export-keys:v1", &dialogue)?;
    let workers = parallel::workers(0);
    let mut files = Vec::new();
    for &(i, _) in &selected {
        let path = dir.join(format!("stem-{i}.wav"));
        let mut file = fs::File::create_new(&path)?;
        file.write_all(&header)?;
        file.set_len(header.len() as u64 + samples * 6)?;
        files.push((path, std::sync::Mutex::new(mix::MixState::default())));
    }
    let media = |s: &mix::Stem| waves.get(&s.sha256).map(Vec::as_slice);
    // Bound shared detector storage even on long scores with many distinct
    // buses. A strip crosses windows sequentially, carrying its exact state.
    let chunk = sound::BLOCK * (128 / buses.max(1)).max(1);
    for start in (0..n).step_by(chunk) {
        let len = chunk.min(n - start);
        let jobs: Vec<_> = selected
            .iter()
            .enumerate()
            .filter(|(_, (_, s))| mix::active(s, start as u64, len))
            .map(|(i, &(_, s))| (i, s))
            .collect();
        if jobs.is_empty() {
            continue;
        }
        let order: Vec<_> = jobs
            .iter()
            .map(|&(_, s)| s)
            .filter(|s| s.duck.is_some())
            .chain(
                dialogue
                    .iter()
                    .copied()
                    .filter(|s| mix::active(s, start as u64, len)),
            )
            .collect();
        let bus = mix::Keys::new(&order, media, start as u64, len)?;
        parallel::map(jobs.len(), workers, |j| {
            let (i, s) = jobs[j];
            let (path, state) = &files[i];
            let mut state = state.lock().unwrap();
            let lo = s.at.max(0) as usize;
            let hi = (s.at as i128 + s.samples as i128).min(n as i128) as usize;
            let from = start.max(lo);
            let to = (start + len).min(hi);
            let mut file = fs::OpenOptions::new().write(true).open(path)?;
            file.seek(SeekFrom::Start(header.len() as u64 + 6 * from as u64))?;
            let mut print = |out: &mut dyn Write| -> Result<()> {
                let mut data = vec![0; sound::BLOCK * 6];
                for pos in (from..to).step_by(sound::BLOCK) {
                    let block = mix::Window {
                        start: pos as u64,
                        len: sound::BLOCK.min(to - pos),
                        end: n as u64,
                        keys: &bus,
                    };
                    let bytes = &mut data[..block.len * 6];
                    let mut frames = bytes.as_chunks_mut::<6>().0.iter_mut();
                    block.channel(s, &waves[&s.sha256], &mut state, |_, pair| {
                        let frame = frames.next().context("long PCM24 tap")?;
                        for (dst, v) in frame.as_chunks_mut::<3>().0.iter_mut().zip(pair) {
                            let sample = pcm24(s, v)?;
                            dst.copy_from_slice(&sample.to_le_bytes()[..3]);
                        }
                        Ok(())
                    })?;
                    ensure!(frames.len() == 0, "short PCM24 tap");
                    out.write_all(bytes)?;
                }
                Ok(())
            };
            // A summed mix cannot be used as a tap. Cache complete short FX
            // prints only, with the picture boundary and dry sidechains pinned.
            if !s.fx.is_empty() && from == lo && to == hi && to - from <= 480_000 {
                let id =
                    ba_data_abi::frames::key("export-pcm24:v2", &(s, n, s.duck.as_ref().map(|_| &keys)))?;
                let pcm = crate::cache::cached(&project.state, &id, || {
                    let mut data = Vec::with_capacity((to - from) * 6);
                    print(&mut data)?;
                    Ok(Pcm24(data))
                })?;
                ensure!(pcm.value.0.len() == (to - from) * 6, "short PCM24 tap");
                file.write_all(&pcm.value.0)?;
            } else {
                print(&mut file)?;
            }
            if to == hi {
                *state = mix::MixState::default();
            }
            Ok(())
        })?;
    }
    let mut audio = parallel::map(selected.len(), workers, |i| {
        let (index, s) = selected[i];
        let name = format!("stem-{index}.wav");
        Ok((
            &s.id,
            json!({"id":s.id,"path":name,"role":s.role,"sample_rate":48_000,"channels":2,
            "codec":"pcm_s24le","samples":samples,"start_offset_samples":0,
            "sha256":ba_data_abi::frames::file_hash(&files[i].0)?}),
        ))
    })?;
    audio.sort_unstable_by_key(|x| x.0);
    Ok(audio.into_iter().map(|(_, a)| a).collect())
}

impl Project {
    /// Stage in a private sibling directory; publish under the revision lease.
    pub fn export_take(&self, out: &Path, expected: Option<u64>) -> Result<Value> {
        self.export(out, expected, None)
    }

    /// Print all active stems (empty selection) or just the named cues,
    /// without resolving, reading or materializing any picture assets.
    pub fn export_audio(&self, out: &Path, expected: Option<u64>, ids: &[String]) -> Result<Value> {
        self.export(out, expected, Some(ids))
    }

    fn export(
        &self,
        out: &Path,
        expected: Option<u64>,
        audio_only: Option<&[String]>,
    ) -> Result<Value> {
        let t = self.snapshot()?;
        ensure!(
            expected.is_none_or(|r| r == t.revision),
            "REV_CONFLICT: stale export"
        );
        t.validate()?;
        ensure!(!out.try_exists()?, "expected a new take directory");
        ensure!(t.end() > 0, "cannot export an empty timeline");
        let parent = out
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        fs::create_dir_all(parent)?;
        let tree = tempfile::Builder::new()
            .prefix("baku-")
            .tempdir_in(parent)?;
        let receipt = if let Some(ids) = audio_only {
            let audio = stems(self, &t, tree.path(), ids)?;
            let mut manifest = json!({"schema":"baku.audio/1","revision":t.revision,"rate":t.rate,"frames":t.end(),"audio":audio});
            fs::write(
                tree.path().join("audio.json"),
                serde_json::to_vec(&manifest)?,
            )?;
            manifest["path"] = json!(out);
            manifest["manifest"] = json!(out.join("audio.json"));
            manifest
        } else {
            compose(self, &t, tree.path())?;
            json!({"path":out,"revision":t.revision,"take":out.join("take.json"),
            "sources":out.join("sources.json"),"rate":t.rate,"frames":t.end(),"clips":t.clips.len()})
        };
        self.promote(&t, || {
            ensure!(!out.try_exists()?, "destination already exists");
            fs::rename(tree.path(), out)?;
            Ok(())
        })?;
        let _ = tree.keep();
        Ok(receipt)
    }
}

fn compose(p: &Project, t: &Timeline, dir: &Path) -> Result<()> {
    let cut = Cut::resolve(
        p,
        t,
        &mut |_, frames, _| {
            bail!("render missing scene frames {frames:?} to the shared store first")
        },
        true,
        &ba_data_abi::frames::Versions::default(),
    )?;
    let (files, events, audio) = std::thread::scope(|scope| -> Result<_> {
        let sound = scope.spawn(|| stems(p, t, dir, &[]));
        let (files, events) = picture(t, dir, &cut)?;
        Ok((files, events, sound.join().unwrap()?))
    })?;
    write_take(
        dir,
        t,
        [0, i32::try_from(t.end())?],
        &files,
        &events,
        &audio,
    )
}

fn picture(t: &Timeline, dir: &Path, cut: &Cut<'_>) -> Result<(Vec<String>, Vec<Value>)> {
    let mut shots = BTreeMap::new();
    for c in &t.clips {
        let i = shots.len();
        shots.entry(&c.shot).or_insert_with(|| format!("shot-{i}"));
    }
    let workers = parallel::workers(u64::from(t.canvas[0]) * u64::from(t.canvas[1]));
    let workers = if t.overlays.is_empty() {
        workers
    } else {
        workers.min(2)
    };
    let mut index = json!({});
    let mut plates = Vec::new();
    for (shot, key) in &shots {
        let take = t.selected(shot)?;
        let [a, b] = take.available;
        let folder = dir.join(key);
        fs::create_dir(&folder)?;
        let events = take
            .events
            .iter()
            .map(serde_json::to_value)
            .collect::<serde_json::Result<Vec<_>>>()?;
        let mut files = vec![];
        for source in a..b {
            let name = format!("{source}.exr");
            plates.push((folder.join(&name), shot.as_str(), source));
            files.push(name);
        }
        write_take(&folder, t, take.available, &files, &events, &[])?;
        index[key] =
            json!({"shot":shot,"pick":t.shots[*shot].pick,"manifest":format!("{key}/take.json")});
    }
    fs::write(
        dir.join("sources.json"),
        serde_json::to_vec(&json!({"shots":index,"clips":t.clips}))?,
    )?;
    let spans = cut.spans();
    let mut joins = Vec::new();
    let mut files = vec![];
    let mut events = vec![];
    let mut ids = BTreeSet::new();
    for c in &t.clips {
        let key = &shots[&c.shot];
        let [a, b] = c.at;
        let take = t.selected(&c.shot)?;
        for frame in a..b {
            let source = c.source_at(frame)?;
            let span = spans[spans.partition_point(|s| s.at[1] <= frame)];
            if span.join
                || t.overlays
                    .iter()
                    .any(|o| o.at[0] <= frame && frame < o.at[1])
            {
                let name = format!("join-{frame}.exr");
                joins.push((dir.join(&name), span, frame));
                files.push(name);
            } else {
                files.push(format!("{key}/{source}.exr"));
            }
            let start = take.events.partition_point(|e| e.source_frame < source);
            for e in take.events[start..]
                .iter()
                .take_while(|e| e.source_frame == source)
            {
                // Preserve phase and signed sample displacement independently.
                // Repeated pictures need unique occurrence IDs.
                let mut event = serde_json::to_value(e)?;
                event["source_frame"] = json!(frame);
                event["meta"] = json!({"source_frame":e.source_frame,"clip":c.id,"event":e.id});
                let mut id = e.id.clone();
                let mut n = ids.len();
                while !ids.insert(id.clone()) {
                    id = format!("hit.{n}");
                    n += 1;
                }
                event["id"] = json!(id);
                events.push(event);
            }
        }
    }
    let lanes = (workers / (plates.len() + joins.len()).max(1)).max(1);
    parallel::map(plates.len() + joins.len(), workers, |i| {
        if let Some((path, shot, source)) = plates.get(i) {
            write_plate(path, &cut.source_image(shot, *source)?, lanes)
        } else {
            let (path, span, frame) = &joins[i - plates.len()];
            write_plate(
                path,
                &cut.image(*span, *frame, Profile::Sdr.video(t))?,
                lanes,
            )
        }
    })?;
    Ok((files, events))
}
