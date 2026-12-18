//! render.frame and render.sequence write the scene's colour mode, as Blender does for a still and
//! every frame of an animation, so the same state gives the same pixels through either command.
//! A BW scene's PNG has one channel. The model-ready preview follows the image's actual
//! transparency, not its channel count, and takes a one-channel PNG.
//! Cycles on the CPU, so it runs without a GPU.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use blender_sys::BlenderEngine;
use serde_json::{Value, json};
use std::path::Path;

/// An emissive plane over part of the frame in front of a black world, and a camera.
const SCENE: &str = r#"
const sc = C.scene;
for (const o of [...D.objects]) D.objects.remove(o, {do_unlink: true});
sc.world = sc.world || D.worlds.new("World");
sc.world.use_nodes = true;
sc.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0;
const me = D.meshes.new("Plane");
me.from_pydata([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], [], [[0, 1, 2, 3]]);
const ob = D.objects.new("Plane", me);
sc.collection.objects.link(ob);
const mat = D.materials.new("Glow");
const nt = mat.node_tree;
nt.nodes.clear();
const em = nt.nodes.new("ShaderNodeEmission");
em.inputs["Color"].default_value = [0.6, 0.3, 0.1, 1];
const out = nt.nodes.new("ShaderNodeOutputMaterial");
nt.links.new(em.outputs[0], out.inputs[0]);
me.materials.append(mat);
const cam = D.objects.new("Cam", D.cameras.new("Cam"));
sc.collection.objects.link(cam);
cam.location = [0.5, 0, 4];
sc.camera = cam;
sc.render.engine = "CYCLES";
sc.render.image_settings.file_format = "PNG";
"#;

fn decoded(path: &Path) -> image::DynamicImage {
    image::open(path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()))
}

/// One Blender per process, so every case shares one test.
#[test]
fn still_and_sequence_frames_use_the_scenes_colour_mode() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let eng = BlenderEngine::init_default(false).expect("ba_init failed");
    // The scaled pixel API must reject implicit scene values and integer
    // overflow before starting a render or allocating an undersized raster.
    for size in [
        [0, 0, 0],
        [65536, 16385, 0],
        [65536, 16385, 100],
        [i32::MAX, 4, 100],
    ] {
        let error = eng
            .render_scaled_pixels(None, None, size, 1, -1)
            .err()
            .unwrap();
        assert_eq!(error.code, blender_sys::BA_ERR_INVALID_ARG);
    }
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("teartest-render-colour-mode");
    let mut cfg = BaConfig {
        gpu: ba_protocol::GpuMode::Off,
        cycles_device: "CPU".into(),
        ..BaConfig::default()
    };
    let dir = std::env::temp_dir().join(format!("ba_colour_mode_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut call = |cmd: &str, params: Value| -> Value {
        handlers
            .dispatch(cmd, &params, &eng, &mut state, &mut cfg, &specs)
            .unwrap_or_else(|e| panic!("{cmd} failed: {e:?}"))
    };
    call("script.run", json!({"code": SCENE}));

    for (mode, transparent) in [("RGB", true), ("RGBA", false), ("BW", true), ("BW", false)] {
        call(
            "script.run",
            json!({"code": format!(
                "C.scene.render.image_settings.color_mode = '{mode}';\n\
                 C.scene.render.film_transparent = {transparent};\nreturn 1;"
            )}),
        );
        let still = dir.join(format!("still-{mode}.png"));
        let seq = dir.join(format!("seq-{mode}"));
        call(
            "render.frame",
            json!({"frame": 1, "width": 32, "height": 18, "samples": 2, "path": still.to_string_lossy()}),
        );
        call(
            "render.sequence",
            json!({"frame_start": 1, "frame_end": 1, "width": 32, "height": 18, "samples": 2,
                   "out_dir": seq.to_string_lossy()}),
        );
        // Odd source dimensions exercise Blender's rounding. This must
        // work for BW too, without switching the scene through TARGA.
        let scaled = dir.join(format!("scaled-{mode}.png"));
        call(
            "render.frame",
            json!({"frame":1,"width":65,"height":37,"percentage":50,"samples":2,"attach":"none","path":scaled}),
        );
        let scaled = decoded(&scaled);
        assert_eq!((scaled.width(), scaled.height()), (32, 18));
        let frame = std::fs::read_dir(&seq)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .find(|p| p.extension().is_some_and(|x| x == "png"))
            .expect("render.sequence wrote a PNG");
        let (a, b) = (decoded(&still), decoded(&frame));
        assert_eq!(scaled.color(), a.color());
        assert_eq!(scaled.as_bytes(), a.as_bytes(), "scaled {mode}");
        let channels = match mode {
            "RGBA" => 4,
            "BW" => 1,
            _ => 3,
        };
        assert_eq!(
            a.color().channel_count(),
            channels,
            "render.frame in a {mode} scene (film_transparent {transparent})"
        );
        assert_eq!(
            b.color().channel_count(),
            channels,
            "render.sequence in a {mode} scene (film_transparent {transparent})"
        );
        assert!(
            a.as_bytes() == b.as_bytes(),
            "render.frame and render.sequence differ in a {mode} scene (film_transparent {transparent})"
        );
    }

    // An opaque frame written as RGBA reaches the model as a JPEG; a transparent one stays a PNG.
    for (transparent, mime) in [(false, "image/jpeg"), (true, "image/png")] {
        call(
            "script.run",
            json!({"code": format!(
                "C.scene.render.image_settings.color_mode = 'RGBA';\n\
                 C.scene.render.film_transparent = {transparent};\nreturn 1;"
            )}),
        );
        let path = dir.join(format!("big-{transparent}.png"));
        let res = call(
            "render.frame",
            json!({"frame": 1, "width": 1600, "height": 900, "samples": 1, "path": path.to_string_lossy()}),
        );
        assert_eq!(
            res["preview"]["mime"], mime,
            "preview of an RGBA frame with film_transparent {transparent}: {res}"
        );
    }

    // A BW frame's preview: the small PNG itself, a large one as a JPEG of its grey.
    call(
        "script.run",
        json!({"code": "C.scene.render.image_settings.color_mode = 'BW';\n\
                        C.scene.render.film_transparent = false;\nreturn 1;"}),
    );
    for (width, height, mime) in [(32, 18, "image/png"), (1600, 900, "image/jpeg")] {
        let path = dir.join(format!("bw-{width}.png"));
        let res = call(
            "render.frame",
            json!({"frame": 1, "width": width, "height": height, "samples": 1,
                   "path": path.to_string_lossy()}),
        );
        assert_eq!(res["preview"]["mime"], mime, "preview of a BW frame: {res}");
        let preview = res["preview"]["path"].as_str().expect("preview path");
        // It decodes, at the frame's size or the model's edge cap.
        let img = decoded(Path::new(preview));
        assert!(
            img.width() <= width && img.width() * height == img.height() * width,
            "preview of a BW frame is {}x{}: {res}",
            img.width(),
            img.height()
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bloom_lights_the_halo_only_for_the_requested_render() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let eng = BlenderEngine::init_default(false).unwrap();
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("render-bloom");
    let mut cfg = BaConfig {
        gpu: ba_protocol::GpuMode::Off,
        cycles_device: "CPU".into(),
        ..BaConfig::default()
    };
    let mut call = |cmd: &str, params: Value| {
        handlers
            .dispatch(cmd, &params, &eng, &mut state, &mut cfg, &specs)
            .unwrap_or_else(|e| panic!("{cmd}: {e:?}"))
    };
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let bar = r#"
        cam.location = [0,0,4]; cam.data.type = 'ORTHO'; cam.data.ortho_scale = 4;
        ob.scale = [0.125,1,1];
        em.inputs["Color"].default_value = [1,1,1,1];
        em.inputs["Strength"].default_value = 20;
        sc.render.film_transparent = false;
        sc.render.use_compositing = false;
        sc.render.dither_intensity = 0;
        sc.view_settings.view_transform = "Standard";
        sc.cycles.use_denoising = false;
    "#;
    call("script.run", json!({"code":format!("{SCENE}\n{bar}")}));
    let probe = json!({"code":"return [C.scene.compositing_node_group?.name ?? null, C.scene.use_nodes, C.scene.render.use_compositing, D.node_groups.length]"});
    let before = call("script.run", probe.clone())["result"].clone();
    assert_eq!(before[0], Value::Null);
    // At 128 px the projected bar spans x=[60,68), y=[32,96). Sample both
    // sides 4..11 pixels beyond its edges, well clear of antialiasing.
    let halo = |path: &Path| {
        let img = decoded(path).to_luma8();
        assert_eq!(img.dimensions(), (128, 128));
        assert!(img.get_pixel(64, 64)[0] > 240);
        let mut sum = 0u32;
        for y in 40..88 {
            for x in (48..56).chain(72..80) {
                sum += u32::from(img.get_pixel(x, y)[0]);
            }
        }
        f64::from(sum) / (48.0 * 16.0 * 255.0)
    };
    let path = dir.join("frame.png");
    let [off, on, muted] = [json!(false), json!(true), json!({"threshold":100})].map(|bloom| {
        call(
            "render.frame",
            json!({"path":path, "width":128, "height":128, "percentage":100, "samples":1, "bloom":bloom}),
        );
        assert_eq!(call("script.run", probe.clone())["result"], before);
        halo(&path)
    });
    eprintln!("Halo luma: off={off:.6}, on={on:.6}, threshold 100={muted:.6}");
    assert!(off < 0.01 && muted < 0.01 && on > off + 0.1);
    call(
        "script.run",
        json!({"code":"C.scene.compositing_node_group = D.node_groups.new('Baku Bloom','CompositorNodeTree')"}),
    );
    let bound = call("script.run", probe.clone())["result"].clone();
    call(
        "render.sequence",
        json!({"out_dir":dir,"frame_start":1,"frame_end":2,"chunk_size":1,"width":128,"height":128,"percentage":100,"samples":1,"bloom":{}}),
    );
    for name in ["frame_0001.png", "frame_0002.png"] {
        assert!((halo(&dir.join(name)) - on).abs() < 0.01);
    }
    assert_eq!(call("script.run", probe)["result"], bound);
}
