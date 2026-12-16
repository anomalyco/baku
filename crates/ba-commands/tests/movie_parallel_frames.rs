//! The movie writer gets the same frames whether its image files are decoded one at a time
//! (one file per ba_movie_append_files call) or in parallel (all files in one call): the MP4s are
//! byte-identical, with and without sound, except the value of the `©day` metadata tag, the wall
//! clock time Blender's writer stamps each movie with (the scene's Date stamp, as stock writes it).
//! Cycles CPU, so it runs without a GPU.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use blender_sys::{BlenderEngine, movie};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

const FRAMES: i32 = 40;

/// A moving, noise-textured plane: every frame differs.
const SCENE: &str = r#"
const sc = C.scene;
for (const o of [...D.objects]) D.objects.remove(o, {do_unlink: true});
sc.render.engine = 'CYCLES';
sc.cycles.samples = 1;
sc.cycles.use_denoising = false;
sc.frame_start = 1;
sc.frame_end = 40;
const me = D.meshes.new('Plane');
me.from_pydata([[-2, -2, 0], [2, -2, 0], [2, 2, 0], [-2, 2, 0]], [], [[0, 1, 2, 3]]);
const ob = D.objects.new('Plane', me);
sc.collection.objects.link(ob);
const mat = D.materials.new('Noise');
const nt = mat.node_tree;
const noise = nt.nodes.new('ShaderNodeTexNoise');
noise.inputs.get('Scale').default_value = 8;
nt.links.new(noise.outputs.get('Color'), nt.nodes.get('Principled BSDF').inputs.get('Emission Color'));
nt.nodes.get('Principled BSDF').inputs.get('Emission Strength').default_value = 1;
me.materials.append(mat);
ob.rotation_euler = [0, 0, 0];
ob.keyframe_insert('rotation_euler', {frame: 1});
ob.rotation_euler = [0, 0, 1.5];
ob.keyframe_insert('rotation_euler', {frame: 40});
const cam = D.objects.new('Cam', D.cameras.new('Cam'));
sc.collection.objects.link(cam);
cam.location = [0, 0, 4];
sc.camera = cam;
return true;
"#;

/// A stereo 16-bit 48 kHz WAV of `seconds` of a tone.
fn write_wav(path: &Path, seconds: f64) {
    let rate = 48000u32;
    let samples = (f64::from(rate) * seconds) as u32;
    let data_len = samples * 4;
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data_len).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&rate.to_le_bytes());
    bytes.extend_from_slice(&(rate * 4).to_le_bytes());
    bytes.extend_from_slice(&4u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_len.to_le_bytes());
    for i in 0..samples {
        let v = ((f64::from(i) / f64::from(rate) * 440.0 * std::f64::consts::TAU).sin() * 8000.0)
            as i16;
        bytes.extend_from_slice(&v.to_le_bytes());
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path, bytes).unwrap();
}

/// The movie with its `©day` value (the encode's date and time) zeroed: the `data` box that
/// follows the tag's header is [size, "data", type, locale, value].
fn without_encode_time(mut movie: Vec<u8>) -> Vec<u8> {
    let tag = b"\xa9day";
    let at = movie
        .windows(4)
        .position(|w| w == tag)
        .expect("the movie has a \u{a9}day tag");
    let data = at + 4;
    assert_eq!(
        &movie[data + 4..data + 8],
        b"data",
        "the \u{a9}day tag's data box"
    );
    let size = u32::from_be_bytes(movie[data..data + 4].try_into().unwrap()) as usize;
    movie[data + 16..data + size].fill(0);
    movie
}

#[test]
fn frames_decoded_in_parallel_give_the_same_movie() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let eng = BlenderEngine::init_default(false).expect("ba_init failed");
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("teartest-movie-parallel");
    let mut cfg = BaConfig {
        gpu: ba_protocol::GpuMode::Off,
        cycles_device: "CPU".into(),
        ..BaConfig::default()
    };
    let mut ok = |cmd: &str, params: Value| -> Value {
        handlers
            .dispatch(cmd, &params, &eng, &mut state, &mut cfg, &specs)
            .unwrap_or_else(|e| panic!("{cmd} failed: {e:?}"))
    };
    let dir = std::env::temp_dir().join(format!("ba_movie_parallel_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    ok("session.reset", json!({"width": 320, "height": 180}));
    ok("script.run", json!({"code": SCENE}));
    let frames_dir = dir.join("frames");
    ok(
        "render.sequence",
        json!({"out_dir": frames_dir, "frame_start": 1, "frame_end": FRAMES}),
    );
    let frames: Vec<PathBuf> = (1..=FRAMES)
        .map(|f| frames_dir.join(format!("frame_{f:04}.png")))
        .collect();
    let wav = dir.join("tone.wav");
    write_wav(&wav, 1.0);
    for audio in [None, Some(wav.as_path())] {
        let encode = |name: &str, one_by_one: bool| -> Vec<u8> {
            let video = dir.join(name);
            movie::begin(&video, [320, 180], (24, 1.0), FRAMES, audio).unwrap();
            if one_by_one {
                for frame in &frames {
                    movie::append_files(std::slice::from_ref(frame)).unwrap();
                }
            } else {
                movie::append_files(&frames).unwrap();
            }
            movie::end().unwrap();
            without_encode_time(std::fs::read(&video).unwrap())
        };
        let serial = encode("serial.mp4", true);
        let parallel = encode("parallel.mp4", false);
        assert!(!serial.is_empty());
        assert!(
            serial == parallel,
            "audio {}: the movies differ ({} and {} bytes, first difference at byte {:?})",
            audio.is_some(),
            serial.len(),
            parallel.len(),
            serial.iter().zip(&parallel).position(|(a, b)| a != b)
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}
