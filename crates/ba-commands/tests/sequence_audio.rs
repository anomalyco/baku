//! render.sequence audio: the encode_mp4 video gets the audio file muxed in as AAC, padded with
//! silence (shorter audio) or cut (longer audio) at the last frame, and exactly as long as the
//! video: the video track is exactly the frames at the scene's rational frame rate (fps /
//! fps_base), and the audio's edit list plays from the encoder's priming to the last video
//! frame's end, to the sample, the movie timescale counting samples; both start at time 0. Read
//! from the MP4's own boxes. Cycles CPU at a few pixels, so it runs without a GPU.

use ba_commands::{HandlerRegistry, SessionState, handlers::jobs};
use ba_protocol::{BaConfig, CommandError, ErrorCode};
use ba_spec::SpecRegistry;
use crate::support::shared_engine;
use serde_json::{Value, json};
use std::path::Path;
use std::sync::{Arc, Mutex, atomic::AtomicBool};

const SCENE: &str = r#"
const sc = C.scene;
bpy.ops.mesh.primitive_cube_add();
const cam = D.objects.new("Cam", D.cameras.new("Cam"));
sc.collection.objects.link(cam);
cam.location = [4, -4, 3];
cam.rotation_euler = [1.1, 0, 0.785];
sc.camera = cam;
"#;

/// A mono 16-bit PCM WAV of `seconds` of a 440 Hz tone.
fn write_wav(path: &Path, rate: u32, seconds: f64) {
    let samples = (rate as f64 * seconds) as u32;
    let mut bytes = Vec::new();
    let data_len = samples * 2;
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data_len).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&rate.to_le_bytes());
    bytes.extend_from_slice(&(rate * 2).to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_len.to_le_bytes());
    for i in 0..samples {
        let t = i as f64 / rate as f64;
        let v = ((t * 440.0 * std::f64::consts::TAU).sin() * 8000.0) as i16;
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path, bytes).unwrap();
}

/// An MP4 track: its handler ("vide", "soun"), its timescale, its samples' durations (stts:
/// count, delta), the movie timescale its edit list counts in and its edit list.
#[derive(Debug)]
struct Track {
    kind: String,
    timescale: u32,
    deltas: Vec<(u32, u32)>,
    movie_timescale: u32,
    /// The edit list's entries: (media time in the track's timescale, duration in the movie's).
    edits: Vec<(i64, u64)>,
}

impl Track {
    /// What the track's samples (stts) add up to, in its timescale.
    fn media(&self) -> u64 {
        self.deltas
            .iter()
            .map(|&(count, delta)| u64::from(count) * u64::from(delta))
            .sum()
    }
}

fn be32(b: &[u8], at: usize) -> u32 {
    u32::from_be_bytes(b[at..at + 4].try_into().unwrap())
}

fn be64(b: &[u8], at: usize) -> u64 {
    u64::from_be_bytes(b[at..at + 8].try_into().unwrap())
}

/// The child boxes of a box's payload: (type, payload).
fn children(data: &[u8]) -> Vec<(String, &[u8])> {
    let mut out = Vec::new();
    let mut at = 0;
    while at + 8 <= data.len() {
        let (mut size, mut header) = (be32(data, at) as usize, 8);
        let kind = String::from_utf8_lossy(&data[at + 4..at + 8]).into_owned();
        if size == 1 {
            size = be64(data, at + 8) as usize;
            header = 16;
        } else if size == 0 {
            size = data.len() - at;
        }
        out.push((kind, &data[at + header..at + size]));
        at += size;
    }
    out
}

fn child<'a>(data: &'a [u8], kind: &str) -> &'a [u8] {
    children(data)
        .into_iter()
        .find(|(k, _)| k == kind)
        .unwrap_or_else(|| panic!("no {kind} box"))
        .1
}

fn tracks(video: &Path) -> Vec<Track> {
    let file = std::fs::read(video).unwrap();
    let moov = child(&file, "moov");
    let mvhd = child(moov, "mvhd");
    let movie_timescale = be32(mvhd, if mvhd[0] == 1 { 20 } else { 12 });
    children(moov)
        .into_iter()
        .filter(|(k, _)| k == "trak")
        .map(|(_, trak)| {
            let mdia = child(trak, "mdia");
            let mdhd = child(mdia, "mdhd");
            let timescale = be32(mdhd, if mdhd[0] == 1 { 20 } else { 12 });
            let kind = String::from_utf8_lossy(&child(mdia, "hdlr")[8..12]).into_owned();
            let stts = child(child(child(mdia, "minf"), "stbl"), "stts");
            let deltas = (0..be32(stts, 4) as usize)
                .map(|i| (be32(stts, 8 + 8 * i), be32(stts, 12 + 8 * i)))
                .collect();
            let edits = children(trak)
                .into_iter()
                .find(|(k, _)| k == "edts")
                .map(|(_, edts)| {
                    let elst = child(edts, "elst");
                    let (v1, count) = (elst[0] == 1, be32(elst, 4) as usize);
                    let entry = if v1 { 20 } else { 12 };
                    (0..count)
                        .map(|i| 8 + i * entry)
                        .map(|at| {
                            if v1 {
                                (be64(elst, at + 8) as i64, be64(elst, at))
                            } else {
                                (be32(elst, at + 4) as i32 as i64, u64::from(be32(elst, at)))
                            }
                        })
                        .collect()
                })
                .unwrap_or_default();
            Track {
                kind,
                timescale,
                deltas,
                movie_timescale,
                edits,
            }
        })
        .collect()
}

/// The video's frames, at `fps / fps_base` (rational: fps_num / fps_den per second), and its
/// audio exactly as long, to the sample: the video's and the audio's edit lists play for
/// `frames * fps_den / fps_num` seconds, both from time 0, and the audio's samples are the
/// encoder's priming (where its edit starts) and exactly that length.
fn assert_audio_ends_with_the_video(
    video: &Path,
    frames: u64,
    fps_num: u64,
    fps_den: u64,
    what: &str,
) {
    let tracks = tracks(video);
    let picture = tracks.iter().find(|t| t.kind == "vide").unwrap();
    let sound = tracks.iter().find(|t| t.kind == "soun").unwrap();
    // Exactly the frames, each fps_den / fps_num s.
    assert_eq!(picture.deltas.len(), 1, "{what}: video {picture:?}");
    let (count, delta) = picture.deltas[0];
    assert_eq!(u64::from(count), frames, "{what}: video {picture:?}");
    assert_eq!(
        u64::from(delta) * fps_num,
        u64::from(picture.timescale) * fps_den,
        "{what}: the frame rate is not {fps_num}/{fps_den}: {picture:?}"
    );
    // The movie timescale counts the audio's samples.
    let movie = u64::from(picture.movie_timescale);
    assert_eq!(
        movie,
        u64::from(sound.timescale),
        "{what}: {picture:?} {sound:?}"
    );
    // The video plays from time 0 for exactly its frames.
    assert_eq!(
        picture.edits.iter().map(|e| e.1).sum::<u64>() * fps_num,
        frames * fps_den * movie,
        "{what}: video {picture:?}"
    );
    assert!(
        picture.edits.iter().all(|e| e.0 >= 0),
        "{what}: video starts late {picture:?}"
    );
    // The audio plays from time 0, from the end of the encoder's priming, for exactly as long.
    let length = frames * fps_den * movie / fps_num;
    assert_eq!(sound.edits.len(), 1, "{what}: audio {sound:?}");
    let (priming, played) = sound.edits[0];
    assert!(priming >= 0, "{what}: audio starts late {sound:?}");
    assert_eq!(
        played, length,
        "{what}: audio plays {played} samples, the video {length}: {sound:?}"
    );
    // And its samples end there: nothing encoded past the video.
    assert_eq!(
        sound.media(),
        priming as u64 + length,
        "{what}: audio samples {sound:?}"
    );
}

#[test]
fn audio_is_muxed_as_long_as_the_frames_at_the_scene_frame_rate() {
    shared_engine(|eng| {
        let handlers = HandlerRegistry::new();
        let specs = SpecRegistry::load_all();
        let mut state = SessionState::new("teartest-sequence-audio");
        let mut cfg = BaConfig {
            gpu: ba_protocol::GpuMode::Off,
            cycles_device: "CPU".into(),
            ..BaConfig::default()
        };
        let mut call = |cmd: &str, params: Value| -> Result<Value, CommandError> {
            handlers.dispatch(cmd, &params, eng, &mut state, &mut cfg, &specs)
        };
        let dir = std::env::temp_dir().join(format!("ba_sequence_audio_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        call("session.reset", json!({"width": 16, "height": 16})).unwrap();
        call("script.run", json!({"code": SCENE})).unwrap();
        call(
            "script.run",
            json!({"code": "C.scene.render.engine = 'CYCLES'\nC.scene.cycles.samples = 1"}),
        )
        .unwrap();
        let mut sequence = |fps: u64,
                            fps_base: f64,
                            frames: u64,
                            audio: &Path|
         -> std::path::PathBuf {
            call(
                "script.run",
                json!({"code": format!("C.scene.render.fps = {fps}; C.scene.render.fps_base = {fps_base}; return 0;")}),
            )
            .unwrap();
            let video = dir.join(format!("shot_{fps}_{frames}.mp4"));
            let events = Arc::new(Mutex::new(Vec::new()));
            let sink = events.clone();
            let scope = jobs::JobScope::new("audio", Arc::new(AtomicBool::new(false)), move |e| {
                sink.lock().unwrap().push(e)
            });
            jobs::with_job_scope(Arc::new(scope), || {
                call(
                    "render.sequence",
                    json!({"out_dir": dir.join("frames"), "frame_start": 1, "frame_end": frames,
                       "encode_mp4": video, "audio": audio}),
                )
            })
            .unwrap_or_else(|e| panic!("render.sequence with {}: {e:?}", audio.display()));
            let events = events.lock().unwrap();
            let stages: Vec<_> = events.iter().map(|e| e.stage.as_str()).collect();
            assert!(stages.ends_with(&["encode", "encoded"]));
            assert_eq!(
                stages.iter().filter(|s| **s == "stats").count(),
                frames as usize
            );
            let first = events.iter().find(|e| e.stage == "stats").unwrap();
            assert_eq!(
                first.frames_done as u64, frames,
                "all native writes precede stats"
            );
            video
        };

        let short = dir.join("short.wav");
        let long = dir.join("long.wav");
        let tone = dir.join("tone.wav");
        write_wav(&short, 48000, 0.2);
        write_wav(&long, 44100, 2.0);
        write_wav(&tone, 48000, 30.0);
        // 23.976 fps: 12 frames last 12 * 1001 / 24000 s = 24,024 samples at 48 kHz; the audio
        // padded with silence (shorter) or cut (longer, and resampled from 44.1 kHz).
        for audio in [&short, &long] {
            let video = sequence(24, 1.001, 12, audio);
            assert_audio_ends_with_the_video(
                &video,
                12,
                24000,
                1001,
                &format!("23.976 fps, {}", audio.display()),
            );
        }
        // 20 s at 24 fps: 960,000 samples, not 960,480 (the last 1024-sample frame, padded).
        let video = sequence(24, 1.0, 480, &tone);
        assert_audio_ends_with_the_video(&video, 480, 24, 1, "24 fps x 480");
        // 33 frames at 25 fps: 1.32 s, 63,360 samples, which no whole number of AAC frames is.
        let video = sequence(25, 1.0, 33, &tone);
        assert_audio_ends_with_the_video(&video, 33, 25, 1, "25 fps x 33");

        let error = call(
            "render.sequence",
            json!({"out_dir": dir.join("frames"), "audio": short}),
        )
        .unwrap_err();
        assert_eq!(error.code, ErrorCode::ValidationError, "{error:?}");
        let error = call(
            "render.sequence",
            json!({"out_dir": dir.join("frames"), "encode_mp4": "x.mp4", "audio": dir.join("missing.wav")}),
        )
        .unwrap_err();
        assert_eq!(error.code, ErrorCode::NotFound, "{error:?}");
        let _ = std::fs::remove_dir_all(&dir);
    });
}
