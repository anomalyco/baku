//! render.sequence audio: the encode_mp4 video gets the audio file muxed in as AAC, padded with
//! silence (shorter audio) or cut (longer audio) at the last frame, timed as stock Blender's movie
//! writer times it: the video track is exactly the frames at the scene's rational frame rate
//! (fps / fps_base); the audio ends within one AAC frame (1024 samples) after the video; each track
//! plays (its edit list) for its length rounded to the movie timescale. Read from the MP4's own
//! boxes. Cycles CPU at 32x18, so it runs without a GPU.

#![cfg(feature = "script")]

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError, ErrorCode};
use ba_spec::SpecRegistry;
use blender_sys::shared_engine;
use serde_json::{Value, json};
use std::path::Path;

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

/// An MP4 track: its handler ("vide", "soun"), its length in seconds as played (the edit list's
/// when it has one, else its media duration), its timescale, its samples' durations (stts: count,
/// delta) and the movie timescale its edit list counts in.
#[derive(Debug)]
struct Track {
    kind: String,
    seconds: f64,
    timescale: u32,
    deltas: Vec<(u32, u32)>,
    movie_timescale: u32,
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
            let (timescale, duration) = if mdhd[0] == 1 {
                (be32(mdhd, 20), be64(mdhd, 24))
            } else {
                (be32(mdhd, 12), u64::from(be32(mdhd, 16)))
            };
            let kind = String::from_utf8_lossy(&child(mdia, "hdlr")[8..12]).into_owned();
            let stts = child(child(child(mdia, "minf"), "stbl"), "stts");
            let deltas = (0..be32(stts, 4) as usize)
                .map(|i| (be32(stts, 8 + 8 * i), be32(stts, 12 + 8 * i)))
                .collect();
            let edited = children(trak)
                .into_iter()
                .find(|(k, _)| k == "edts")
                .map(|(_, edts)| {
                    let elst = child(edts, "elst");
                    let (v1, count) = (elst[0] == 1, be32(elst, 4) as usize);
                    let entry = if v1 { 20 } else { 12 };
                    (0..count)
                        .map(|i| 8 + i * entry)
                        .filter(|&at| {
                            if v1 {
                                be64(elst, at + 8) as i64 != -1
                            } else {
                                be32(elst, at + 4) as i32 != -1
                            }
                        })
                        .map(|at| {
                            if v1 {
                                be64(elst, at)
                            } else {
                                u64::from(be32(elst, at))
                            }
                        })
                        .sum::<u64>() as f64
                        / f64::from(movie_timescale)
                });
            Track {
                kind,
                seconds: edited.unwrap_or(duration as f64 / f64::from(timescale)),
                timescale,
                deltas,
                movie_timescale,
            }
        })
        .collect()
}

#[test]
fn audio_is_muxed_at_the_frames_at_the_scene_frame_rate() {
    shared_engine(false, |eng| {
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
        call("session.reset", json!({"width": 32, "height": 18})).unwrap();
        call("script.run", json!({"code": SCENE})).unwrap();
        call(
            "script.run",
            json!({"code": "C.scene.render.engine = 'CYCLES'\nC.scene.cycles.samples = 1"}),
        )
        .unwrap();
        // 23.976 fps: 12 frames last 12 * 1001 / 24000 s.
        call(
            "script.run",
            json!({"code": "C.scene.render.fps_base = 1.001"}),
        )
        .unwrap();
        let expected = 12.0 * 1001.0 / 24000.0;

        let short = dir.join("short.wav");
        let long = dir.join("long.wav");
        write_wav(&short, 48000, 0.2);
        write_wav(&long, 44100, 2.0);
        for audio in [&short, &long] {
            let video = dir.join("shot.mp4");
            call(
                "render.sequence",
                json!({"out_dir": dir.join("frames"), "frame_start": 1, "frame_end": 12,
                       "encode_mp4": video, "audio": audio}),
            )
            .unwrap_or_else(|e| panic!("render.sequence with {}: {e:?}", audio.display()));
            let tracks = tracks(&video);
            let picture = tracks.iter().find(|t| t.kind == "vide").unwrap();
            let sound = tracks.iter().find(|t| t.kind == "soun").unwrap();
            // Exactly the 12 frames, each 1001/24000 s.
            assert_eq!(picture.deltas.len(), 1, "video {picture:?}");
            let (count, delta) = picture.deltas[0];
            assert_eq!(count, 12, "video {picture:?}");
            assert_eq!(
                u64::from(delta) * 24000,
                u64::from(picture.timescale) * 1001,
                "the frame rate is not 24000/1001: {picture:?}"
            );
            // Played for the frames' length, rounded to the movie timescale.
            let tick = 1.0 / f64::from(picture.movie_timescale);
            assert!(
                (picture.seconds - expected).abs() <= tick,
                "video {picture:?}, expected {expected} s"
            );
            // Padded (short) or cut (long) at the last frame, within one AAC frame after it.
            let aac_frame = 1024.0 / f64::from(sound.timescale);
            assert!(
                sound.seconds >= expected - tick && sound.seconds <= expected + aac_frame + tick,
                "{}: audio {sound:?}, expected {expected} s to one AAC frame more",
                audio.display()
            );
        }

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
