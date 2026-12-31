//! Standalone CPU editing gate. Timed from before fixture generation; no
//! model/network, Blender, process launches or prepopulated artifacts.
mod assembly;
mod history;
mod latency;
mod oracle;
mod studio;
use anyhow::{Result, bail, ensure};
use ba_edit::{Build, Op, Project, Timeline, codec};
use ba_data_abi::frames::{Frozen, Store};
use image::{Rgb, RgbImage};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

const SIZE: [u32; 2] = [160, 90];
const N: usize = 176_000;
const FIRST: i32 = 3074;

fn render(run: &[i32], dir: &Path) -> Result<()> {
    for &f in run {
        let id = (f - FIRST) as u8;
        let image = RgbImage::from_fn(SIZE[0], SIZE[1], |x, y| {
            if (x / 16 == u32::from(id % 10)) && y < 32 {
                Rgb([240, 230, 60])
            } else {
                Rgb([32 + id * 4; 3])
            }
        });
        let bytes = ba_imaging::encode_png_rgb8(&image).map_err(anyhow::Error::msg)?;
        fs::write(ba_data_abi::frames::path(dir, f), bytes)?;
    }
    Ok(())
}

fn fixture(dir: &Path, frozen: &Frozen) -> Result<Timeline> {
    let mut seed = 0xd3457193_u32;
    for (name, n) in [("bed", 144000), ("voice", 24000), ("pass", 24000)] {
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: 48_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut wav = hound::WavWriter::create(dir.join(format!("{name}.wav")), spec)?;
        for _ in 0..n {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            let noise = if seed & 1 == 0 { 1i16 } else { -1 };
            let pair = match name {
                "bed" => [noise * 2600, 0],
                "voice" => [0, noise * 6000],
                _ => [0, noise * 4800],
            };
            wav.write_sample(pair[0])?;
            wav.write_sample(pair[1])?;
        }
        wav.finalize()?;
    }
    Ok(serde_json::from_value(json!({
        "schema":"baku.edit/1","rate":[24,1],"canvas":SIZE,
        "shots":{
            "plate":{"pick":"v1","takes":{"v1":{"available":[3074,3124],"source":{"kind":"scene","frozen":frozen}}}},
            "insert":{"pick":"blue","takes":{
                "blue":{"available":[-12,20],"source":{"kind":"solid","rgb":[40,88,208]}},
                "green":{"available":[-12,20],"source":{"kind":"solid","rgb":[60,184,90]}}}},
            "card":{"pick":"eyes","takes":{"eyes":{"available":[0,12],"source":{"kind":"card","title":"BAKU","ink":[255,255,255],"background":[16,20,36],"blink":[3,10]}}}},
            "tail":{"pick":"black","takes":{"black":{"available":[0,6],"source":{"kind":"solid","rgb":[0,0,0]}}}}
        },
        "chapters":[{"id":"cut","at":[0,88],"contract_frames":88}],
        "clips":[
            {"id":"a","shot":"plate","at":[0,50],"source_in":3074},
            {"id":"b","shot":"insert","at":[50,58],"beat":"hit"},
            {"id":"c","shot":"plate","at":[58,70],"source_in":3074,"ramp":[[0,3074],[6,3077],[12,3086]]},
            {"id":"d","shot":"card","at":[70,82],"beat":"title"},
            {"id":"e","shot":"tail","at":[82,88]}],
        "beats":[{"id":"hit","sample":100000},{"id":"title","sample":140000}],
        "stems":[
            {"id":"bed","source":"bed.wav","role":"music","samples":144000,"duck":{"key":"voice","depth_db":6,"attack":32,"release":128}},
            {"id":"voice","source":"voice.wav","at":48000,"role":"dialogue","samples":24000},
            {"id":"pass","source":"pass.wav","at":24000,"role":"sfx","samples":24000}]
    }))?)
}

fn path(root: &Path, b: &Build) -> PathBuf {
    root.join("masters").join(&b.generation).join("sdr.mp4")
}

fn visuals(root: &Path, t: &Timeline, b: &Build) -> Result<()> {
    let v = b.movies[0].profile.video(t);
    let mut ramp = Vec::new();
    let mut blink = Vec::new();
    let pcm = codec::decode(&path(root, b), v, 88, N, |i, planes| {
        let y = planes[0];
        if (58..70).contains(&i) {
            ramp.push(y[60 * 160 + 80]);
        }
        if (70..82).contains(&i) {
            let eyes = (72..78)
                .flat_map(|row| &y[row * 160 + 48..row * 160 + 58])
                .filter(|&&x| x > 150)
                .count();
            blink.push(eyes);
        }
        if i >= 82 {
            ensure!(y.iter().all(|&value| value <= 17), "nonblack tail");
        }
        Ok(())
    })?;
    ensure!(
        ramp[0] == ramp[1]
            && ramp[2] == ramp[3]
            && ramp[4] == ramp[5]
            && ramp[5] < ramp[6]
            && ramp[11] > ramp[6] + 12,
        "decoded retime {ramp:?}"
    );
    ensure!(
        blink.len() == 12
            && blink
                .iter()
                .enumerate()
                .all(|(i, &n)| if (3..10).contains(&i) { n <= 7 } else { n >= 9 }),
        "decoded blink {blink:?}"
    );
    ensure!(
        pcm[164_000 * 2..].iter().all(|s| s.abs() < 1e-6),
        "nonsilent black tail"
    );
    Ok(())
}

fn trial(root: &Path) -> Result<Value> {
    let start = Instant::now();
    let assembly = assembly::check()?;
    let source = Frozen::new(
        SIZE,
        &"synthetic numbered image sequence",
        &"cpu-fixture-v1",
    )?;
    let frames: Vec<i32> = (FIRST..FIRST + 50).collect();
    let p = Project::open(root)?;
    let t = fixture(root, &source)?;
    p.init(t.clone())?;
    let shared = Store::new(root.join("forward"));
    let p = p.with_store(shared.clone());
    // This is the exact production sequence adapter's store call. The CPU
    // provider replaces only the native Cycles call inside a rendered run.
    // Run the two isolated cold producers concurrently. Neither can see the
    // other's receipts. Reusing either store below must be a pure read.
    let reverse = Store::new(root.join("reverse"));
    let primed = Instant::now();
    let ((first, cold), editor) = std::thread::scope(|s| -> Result<_> {
        let sequence = s.spawn(|| shared.resolve(&source, &frames, 1, 50, None, render));
        let editor = p
            .clone()
            .with_store(reverse.clone())
            .build_with(Some(0), |_, run, dir| render(run, dir))?;
        Ok((sequence.join().expect("sequence worker panicked")?, editor))
    })?;
    let first_build = primed.elapsed();
    ensure!(
        cold.rendered == 50 && cold.runs == [[3074, 3123, 1]],
        "cold render"
    );
    let original = p.build(Some(0))?;
    ensure!(
        original.movies[0].sha256 == editor.movies[0].sha256
            && editor.sources["plate"].rendered == 50,
        "inconsistent independent cold stores"
    );
    let (after, reads) =
        reverse.resolve(&source, &frames, 1, 50, None, |_, _| bail!("reverse miss"))?;
    ensure!(
        after.frames == first.frames && reads.hit_verified == 50 && reads.rendered == 0,
        "edit -> sequence"
    );
    ensure!(
        original.beats.iter().all(|b| b.locked && b.residual == 0)
            && original.sources["plate"].hit_verified == 50
            && original.sources["plate"].rendered == 0,
        "sequence -> edit"
    );
    let base = oracle::inspect(&path(root, &original))?;
    let before = p.audio_source(Some(0))?;
    let pcm = before.read(0, N)?;
    let duck = 20. * (pcm[60_000 * 2].abs() / pcm[12_000 * 2].abs()).log10();
    ensure!(
        (duck + 6.).abs() < 0.001 && pcm[120000 * 2].abs() == pcm[12000 * 2].abs(),
        "duck/release: {duck}"
    );
    let start_audio = Instant::now();
    p.apply(
        0,
        "louder",
        vec![Op::Gain {
            stem: "pass".into(),
            gain_ratio: [6, 5],
        }],
    )?;
    let audio = p.build(Some(1))?;
    let audio_ms = start_audio.elapsed().as_secs_f64() * 1e3;
    let boosted = oracle::inspect(&path(root, &audio))?;
    ensure!(
        base.video == boosted.video
            && base.audio != boosted.audio
            && audio.movies[0].segments.iter().all(|s| !s.encoded),
        "audio edit touched video"
    );
    ensure!(
        audio.aac_encoded && audio.remixed == [[24000, 48000]],
        "audio locality {:?}",
        audio.remixed
    );
    let louder = p.audio_source(Some(1))?.read(0, N)?;
    ensure!(
        louder[..48000] == pcm[..48000]
            && louder[96000..] == pcm[96000..]
            && (48000..96000).step_by(2).all(|i| pcm[i] == louder[i]),
        "unrelated PCM changed"
    );
    let boost = 20. * (louder[60_001] / pcm[60_001]).log10();
    ensure!(
        (boost - 1.583625).abs() < 0.001,
        "incorrect gain: {boost} dB"
    );
    ensure!(
        before.read(30000, 1)?[1] == pcm[60_001],
        "revision pin lost"
    );
    let start_picture = Instant::now();
    p.apply(
        1,
        "green",
        vec![Op::Pick {
            shot: "insert".into(),
            take: "green".into(),
        }],
    )?;
    let swap = p.build(Some(2))?;
    let picture_ms = start_picture.elapsed().as_secs_f64() * 1e3;
    let changed = oracle::inspect(&path(root, &swap))?;
    ensure!(
        changed.video.len() == 88
            && changed.video[..50] == boosted.video[..50]
            && changed.video[58..] == boosted.video[58..]
            && changed.video[50..58] != boosted.video[50..58],
        "unrelated video packets changed"
    );
    let dirty: Vec<_> = swap.movies[0]
        .segments
        .iter()
        .filter(|s| s.encoded)
        .map(|s| s.at)
        .collect();
    ensure!(
        dirty == [[50, 58]]
            && changed.audio == boosted.audio
            && !swap.aac_encoded
            && swap.remixed.is_empty(),
        "wrong dirty cut: {dirty:?}"
    );
    ensure!(
        [base.samples, boosted.samples, changed.samples] == [N as u32; 3],
        "AAC presentation drift"
    );
    ensure!(
        swap.movies[0]
            .qa
            .alignment
            .iter()
            .any(|a| a.lag_samples == Some(0)),
        "inconclusive seeded sync"
    );
    visuals(root, &t, &swap)?;
    for r in &first.frames {
        if (3086..=3088).contains(&r.frame) {
            fs::write(shared.blob(r)?, [])?;
        }
        if (3092..=3097).contains(&r.frame) {
            fs::write(shared.blob(r)?, b"corrupt png")?;
        }
    }
    let mut actual = Vec::new();
    let repair = p.build_with(Some(2), |_, run, dir| {
        actual.push([run[0], run[run.len() - 1]]);
        render(run, dir)
    })?;
    let recovery = &repair.sources["plate"];
    ensure!(
        actual == [[3086, 3088], [3092, 3097]]
            && recovery.hit_verified == 41
            && recovery.rejected == 9
            && recovery.rendered == 9,
        "incorrect recovery {actual:?}"
    );
    ensure!(
        repair.movies[0].segments.iter().all(|s| !s.encoded)
            && repair.movies[0].sha256 == swap.movies[0].sha256,
        "downstream reuse after identical recovery"
    );
    ensure!(
        audio_ms < 1000. && picture_ms < 2000.,
        "warm rebuild exceeded gate: {audio_ms} / {picture_ms} ms"
    );
    Ok(
        json!({"schema":"edit-fast/1","cost_usd":0,"gpu":false,"assembly":assembly,
        "source":{"sequence_to_edit":50,"edit_to_sequence":reads.hit_verified,"corruption":recovery},
        "audio":{"gain_db":boost,"duck_db":duck,"aac_samples":changed.samples,"lag_samples":0,"pcm":audio.remixed,"video_encodes":0,"ms":audio_ms},
        "picture":{"dirty":dirty,"copied_packets":80,"audio_encodes":0,"blink":[73,80],"black":[82,88],"ms":picture_ms},
        "cold_build_ms":first_build.as_secs_f64()*1e3,"elapsed_ms":start.elapsed().as_secs_f64()*1e3}),
    )
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if let [flag, dir] = args.as_slice() {
        let root = Path::new(dir);
        match flag.as_str() {
            "--studio-fixture" => {
                studio::fixture(root, 0x53)?;
                println!("{}", studio::BRIEF);
                return Ok(());
            }
            "--studio-check" => {
                println!("{}", studio::check(root)?);
                return Ok(());
            }
            _ => {}
        }
    }
    if args == ["--latency"] {
        let report = latency::run()?;
        println!("{report}");
        ensure!(report["passed"] == true, "warm 720p latency exceeded gate");
        return Ok(());
    }
    ensure!(
        args.is_empty() || args == ["--check"],
        "usage: ba-edit-fast [--check|--latency|--studio-fixture DIR|--studio-check DIR]"
    );
    let clock = Instant::now();
    let dir = tempfile::tempdir()?;
    let root = dir.path().join("film");
    fs::create_dir(&root)?;
    let mut result = trial(&root)?;
    let history = Instant::now();
    result["project"] = history::check(&root)?;
    result["project"]["ms"] = json!(history.elapsed().as_secs_f64() * 1e3);
    result["studio"] = studio::trial(&dir.path().join("studio"), 0x53)?;
    dir.close()?;
    let ms = clock.elapsed().as_secs_f64() * 1e3;
    result["elapsed_ms"] = json!(ms);
    result["passed"] = json!(ms <= 3000.);
    println!("{result}");
    ensure!(ms <= 3000., "edit-fast exceeded 3 s: {ms} ms");
    Ok(())
}
