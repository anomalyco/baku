//! Native engine oracle for the Cycles worker parity tests.
//!
//! Runs in a fresh child process, builds the fixture on `NativeEngine` and
//! writes `oracle.exr` (float32) and `oracle.png` (AgX/sRGB display).
#![allow(dead_code)]

use ba_commands::NativeEngine;
use ba_core::dom::{Kind, StorageField};
use serde_json::json;
use std::path::Path;

fn script(fixture: &str, device: &str, denoise: bool, uv: &[f32]) -> String {
    let device = match device {
        "CPU" => "CPU",
        "OPTIX" | "CUDA" | "METAL" | "HIP" | "ONEAPI" => "GPU",
        other => panic!("unsupported oracle device {other}"),
    };
    let fixture_material = match fixture {
        "cube" | "grid" | "motion" | "volume" | "hair" | "bake" | "lease" => {
            r#"
bsdf.inputs.get('Base Color').default_value = [0.8, 0.8, 0.8, 1.0];
bsdf.inputs.get('Roughness').default_value = 0.5;
"#
        }
        "moon" | "plane" => {
            r#"
bsdf.inputs.get('Roughness').default_value = 0.5;
"#
        }
        other => panic!("unknown oracle fixture {other}"),
    };
    let light = if fixture == "moon" {
        r#"
let light = D.objects.get('Light');
if (!light) {
  light = D.objects.new('Light', D.lights.new('Light', 'SUN'));
  sc.collection.objects.link(light);
}
light.location = [4.0, 1.0, 6.0];
light.rotation_euler = [0.0, 0.0, 0.0];
light.data.type = 'SUN';
light.data.energy = 3.0;
light.data.angle = 0.0;
light.data.color = [1.0, 1.0, 1.0];
"#
    } else {
        r#"
let light = D.objects.get('Light');
if (!light) {
  light = D.objects.new('Light', D.lights.new('Light', 'POINT'));
  sc.collection.objects.link(light);
}
light.location = [4.0, 1.0, 6.0];
light.rotation_euler = [0.0, 0.0, 0.0];
light.data.type = 'POINT';
light.data.energy = 1000.0;
light.data.color = [1.0, 1.0, 1.0];
light.data.shadow_soft_size = 0.0;
"#
    };
    let uv_block = if uv.is_empty() {
        String::new()
    } else {
        let values = serde_json::to_string(uv).unwrap();
        let expected = uv.len() / 2;
        format!(
            r#"
const uv_layer = me.uv_layers.new({{name: 'UVMap'}});
const uv_data = uv_layer.data;
if (uv_data.length !== {expected}) throw new Error('UV corner count mismatch: ' + uv_data.length);
uv_data.foreach_set('uv', new Float32Array({values}));
"#
        )
    };
    r#"
const sc = C.scene;
const cage = D.objects.get('Cube');
if (!sc.collection.objects.get('Cube')) sc.collection.objects.link(cage);
const me = cage.data;
__UV__
cage.location = [0.0, 0.0, 0.0];
cage.rotation_euler = [0.0, 0.0, 0.0];
cage.scale = [1.0, 1.0, 1.0];

let cam = D.objects.get('Camera');
if (!cam) {
  cam = D.objects.new('Camera', D.cameras.new('Camera'));
  sc.collection.objects.link(cam);
}
cam.location = [0.0, 0.0, 6.0];
cam.rotation_euler = [0.0, 0.0, 0.0];
cam.scale = [1.0, 1.0, 1.0];
cam.data.type = 'PERSP';
cam.data.lens = 50.0;
cam.data.sensor_width = 36.0;
cam.data.clip_start = 0.1;
cam.data.clip_end = 1000.0;
sc.camera = cam;

__LIGHT__

if (!sc.world) sc.world = D.worlds.new('World');
sc.world.use_nodes = true;
const wt = sc.world.node_tree;
const wbg = wt.nodes.get('Background');
if (wbg) {
  wbg.inputs.get('Color').default_value = [0.05, 0.05, 0.05, 1.0];
  wbg.inputs.get('Strength').default_value = 1.0;
}

const mat = D.materials.new('Oracle');
mat.use_nodes = true;
const nt = mat.node_tree;
const bsdf = nt.nodes.get('Principled BSDF');
__MATERIAL__
for (const m of me.materials.values()) me.materials.unlink(m);
me.materials.append(mat);

sc.render.engine = 'CYCLES';
sc.render.resolution_x = 512;
sc.render.resolution_y = 512;
sc.render.resolution_percentage = 100;
sc.render.dither_intensity = 0.0;
sc.render.film_transparent = false;
sc.render.use_file_extension = false;
sc.cycles.samples = __SAMPLES__;
sc.cycles.seed = 0;
sc.cycles.use_adaptive_sampling = false;
sc.cycles.use_denoising = __DENOISE__;
sc.cycles.denoiser = 'OPENIMAGEDENOISE';
sc.cycles.denoising_use_gpu = false;
sc.cycles.device = '__DEVICE__';
sc.view_settings.view_transform = 'AgX';
sc.view_settings.look = 'None';
sc.view_settings.exposure = 0.0;
sc.view_settings.gamma = 1.0;
sc.display_settings.display_device = 'sRGB';
"#
    .replace("__UV__", &uv_block)
    .replace("__LIGHT__", light)
    .replace("__MATERIAL__", fixture_material)
    .replace("__DENOISE__", if denoise { "true" } else { "false" })
    .replace("__DEVICE__", device)
}

fn wire_fixture_nodes(eng: &mut NativeEngine, fixture: &str) {
    // Ensure World Background node has Color [0.05, 0.05, 0.05, 1.0] and Strength 1.0
    let scene = eng.active_scene().unwrap();
    if let Ok(world) = eng.find(Kind::World, "World") {
        let wtree = eng.ensure_node_tree(world, "World Nodetree").unwrap();
        if eng.find_node(wtree, "Background").is_err() {
            let bg = eng
                .create_node(wtree, "ShaderNodeBackground", "Background")
                .unwrap();
            let col = eng
                .create_input_socket(bg, "NodeSocketColor", "Color", "Color")
                .unwrap();
            eng.set_socket_color(col, [0.05, 0.05, 0.05, 1.0]).unwrap();
            let str_sock = eng
                .create_input_socket(bg, "NodeSocketFloat", "Strength", "Strength")
                .unwrap();
            eng.set_socket_float(str_sock, 1.0).unwrap();
            let bg_out = eng
                .create_output_socket(bg, "NodeSocketShader", "Background", "Background")
                .unwrap();
            let wout = eng
                .create_node(wtree, "ShaderNodeOutputWorld", "World Output")
                .unwrap();
            let surf = eng
                .create_input_socket(wout, "NodeSocketShader", "Surface", "Surface")
                .unwrap();
            eng.create_input_socket(wout, "NodeSocketShader", "Volume", "Volume")
                .unwrap();
            eng.create_link(wtree, bg, bg_out, wout, surf).unwrap();
        }
        let _ = scene;
    }

    if fixture == "plane" {
        let mat = eng.find(Kind::Material, "Oracle").unwrap();
        let tree = eng.node_tree(mat).unwrap().unwrap();
        let bsdf = eng.find_node(tree, "Principled BSDF").unwrap();
        let base_color = eng.find_socket(bsdf, "Base Color").unwrap();
        let image = eng.find(Kind::Image, "texture.png").unwrap();
        let tex = eng
            .create_node(tree, "ShaderNodeTexImage", "Image Texture")
            .unwrap();
        eng.create_node_storage(tex, "NodeTexImage", &[]).unwrap();
        eng.set_ptr(tex, "image", Some(image)).unwrap();
        eng.create_input_socket(tex, "NodeSocketVector", "Vector", "Vector")
            .unwrap();
        let color = eng
            .create_output_socket(tex, "NodeSocketColor", "Color", "Color")
            .unwrap();
        eng.create_output_socket(tex, "NodeSocketFloat", "Alpha", "Alpha")
            .unwrap();
        eng.create_link(tree, tex, color, bsdf, base_color).unwrap();
    } else if fixture == "moon" {
        let mat = eng.find(Kind::Material, "Oracle").unwrap();
        let tree = eng.node_tree(mat).unwrap().unwrap();
        let bsdf = eng.find_node(tree, "Principled BSDF").unwrap();
        let base_color = eng.find_socket(bsdf, "Base Color").unwrap();
        let bsdf_normal = eng.find_socket(bsdf, "Normal").unwrap();

        let noise = eng
            .create_node(tree, "ShaderNodeTexNoise", "Noise Texture")
            .unwrap();
        eng.create_node_storage(
            noise,
            "NodeTexNoise",
            &[
                StorageField::Int("dimensions", 3),
                StorageField::Int("type", 1),
                StorageField::Int("normalize", 1),
            ],
        )
        .unwrap();
        eng.create_input_socket(noise, "NodeSocketVector", "Vector", "Vector")
            .unwrap();
        for (name, idname, val) in [
            ("W", "NodeSocketFloat", 0.0_f32),
            ("Scale", "NodeSocketFloat", 4.0),
            ("Detail", "NodeSocketFloat", 2.0),
            ("Roughness", "NodeSocketFloatFactor", 0.5),
            ("Lacunarity", "NodeSocketFloat", 2.0),
            ("Offset", "NodeSocketFloat", 0.0),
            ("Gain", "NodeSocketFloat", 1.0),
            ("Distortion", "NodeSocketFloat", 0.0),
        ] {
            let s = eng.create_input_socket(noise, idname, name, name).unwrap();
            eng.set_socket_float(s, val).unwrap();
        }
        let noise_fac = eng
            .create_output_socket(noise, "NodeSocketFloatFactor", "Fac", "Factor")
            .unwrap();
        eng.create_output_socket(noise, "NodeSocketColor", "Color", "Color")
            .unwrap();

        let cb_floats = {
            let dna = eng.document().dna();
            let cb = dna.find("ColorBand").unwrap();
            let data_field = dna.field(cb, "data").unwrap();
            let stop_ty = dna.find("CBData").unwrap();
            let stride = data_field.size / 32 / 4;
            let mut buf = vec![0.0_f32; data_field.size / 4];
            let off = |name: &str| dna.field(stop_ty, name).unwrap().offset / 4;
            buf[off("a")] = 1.0;
            for name in ["r", "g", "b", "a", "pos"] {
                buf[stride + off(name)] = 1.0;
            }
            buf
        };
        let ramp = eng
            .create_node(tree, "ShaderNodeValToRGB", "Color Ramp")
            .unwrap();
        eng.create_node_storage(
            ramp,
            "ColorBand",
            &[
                StorageField::Int("tot", 2),
                StorageField::Int("ipotype", 0),
                StorageField::Floats("data", &cb_floats),
            ],
        )
        .unwrap();
        let ramp_fac = eng
            .create_input_socket(ramp, "NodeSocketFloatFactor", "Fac", "Factor")
            .unwrap();
        let ramp_color = eng
            .create_output_socket(ramp, "NodeSocketColor", "Color", "Color")
            .unwrap();
        eng.create_output_socket(ramp, "NodeSocketFloat", "Alpha", "Alpha")
            .unwrap();

        let bump = eng.create_node(tree, "ShaderNodeBump", "Bump").unwrap();
        for (name, idname, val) in [
            ("Strength", "NodeSocketFloatFactor", 0.2_f32),
            ("Distance", "NodeSocketFloat", 0.1),
            ("Filter Width", "NodeSocketFloat", 0.1),
            ("Height", "NodeSocketFloat", 0.0),
        ] {
            let s = eng.create_input_socket(bump, idname, name, name).unwrap();
            eng.set_socket_float(s, val).unwrap();
        }
        eng.create_input_socket(bump, "NodeSocketVector", "Normal", "Normal")
            .unwrap();
        let bump_height = eng.find_socket(bump, "Height").unwrap();
        let bump_normal = eng
            .create_output_socket(bump, "NodeSocketVector", "Normal", "Normal")
            .unwrap();

        eng.create_link(tree, noise, noise_fac, ramp, ramp_fac)
            .unwrap();
        eng.create_link(tree, ramp, ramp_color, bsdf, base_color)
            .unwrap();
        eng.create_link(tree, noise, noise_fac, bump, bump_height)
            .unwrap();
        eng.create_link(tree, bump, bump_normal, bsdf, bsdf_normal)
            .unwrap();

    }
}

/// Render one fixture into `dir/oracle.exr` and `dir/oracle.png`.
pub fn render(dir: &Path, fixture: &str, device: &str, denoise: bool) {
    render_samples(dir, fixture, device, denoise, 4);
}

pub fn render_samples(dir: &Path, fixture: &str, device: &str, denoise: bool, samples: i32) {
    render_position(dir, fixture, device, denoise, samples, 0.);
}

pub fn render_position(
    dir: &Path,
    fixture: &str,
    device: &str,
    denoise: bool,
    samples: i32,
    shift: f32,
) {
    std::fs::create_dir_all(dir).unwrap();
    let gpu = !device.eq_ignore_ascii_case("CPU");
    let mut eng = NativeEngine::init_default(gpu).expect("NativeEngine::init_default");
    let (_, device_info) = ba_commands::handlers::render::activate_cycles_device(&mut eng, device)
        .unwrap_or_else(|e| panic!("activate_cycles_device({device}): {e}"));
    eprintln!("device {}", device_info.trim());

    if fixture == "plane" {
        let texture = dir.join("texture.png");
        assert!(
            texture.is_file(),
            "plane oracle needs {}",
            texture.display()
        );
        eng.create_packed_image(
            "texture.png",
            &texture.to_string_lossy(),
            &std::fs::read(&texture).expect("read texture.png"),
        )
        .expect("create_packed_image texture.png");
    }
    let (xyz, triangles, uv) = super::mesh(fixture);
    assert_eq!(xyz.len() % 3, 0, "mesh positions must be xyz");
    assert_eq!(triangles.len() % 3, 0, "mesh triangles must be triples");
    assert_eq!(uv.len() % 2, 0, "mesh uv must be pairs");
    if !uv.is_empty() {
        assert_eq!(uv.len() / 2, triangles.len(), "uv per triangle corner");
    }

    let deferred_mesh = uv.is_empty() && fixture != "motion";
    let sizes = vec![3i32; triangles.len() / 3];
    if deferred_mesh {
        eng.mesh_upload(
            "Cube",
            &[0., 0., 0., 1., 0., 0., 0., 1., 0.],
            &[0, 1, 2],
            &[3],
            false,
        )
        .expect("mesh_upload placeholder Cube");
    } else {
        eng.mesh_upload("Cube", &xyz, &triangles, &sizes, false)
            .expect("mesh_upload Cube");
    }

    let mut script = script(fixture, device, denoise, &uv)
        .replace("__SAMPLES__", &samples.to_string());
    if shift != 0. {
        script.push_str(&format!("\ncage.location = [{shift}, 0, 0];"));
    }
    match fixture {
        "motion" => script.push_str(&super::fixture::motion::setup()),
        "hair" => script.push_str(&super::fixture::hair::setup()),
        "volume" => script.push_str(&super::fixture::volume::setup(dir)),
        _ => {}
    }
    let handlers = ba_commands::HandlerRegistry::new();
    let specs = ba_commands::spec_abi::SpecRegistry::load_all();
    let mut state = ba_commands::SessionState::new("ba-cycles-oracle");
    let mut config = ba_core::engine_abi::BaConfig {
        gpu: if gpu {
            ba_core::engine_abi::GpuMode::On
        } else {
            ba_core::engine_abi::GpuMode::Off
        },
        cycles_device: device.to_string(),
        ..Default::default()
    };
    handlers
        .dispatch(
            "script.run",
            &json!({"code": script, "atomic": false}),
            &mut eng,
            &mut state,
            &mut config,
            &specs,
        )
        .unwrap_or_else(|e| panic!("oracle scene setup failed: {e:?}"));

    wire_fixture_nodes(&mut eng, fixture);
    eng.rna_set_str("scene.render.image_settings.file_format", "OPEN_EXR")
        .unwrap();
    eng.rna_set_str("scene.render.image_settings.color_mode", "RGBA")
        .unwrap();
    eng.rna_set_bool("scene.render.use_file_extension", false)
        .unwrap();
    if deferred_mesh {
        eng.mesh_upload("Cube", &xyz, &triangles, &sizes, false)
            .expect("mesh_upload Cube");
    }
    drop((xyz, triangles, sizes));

    if fixture == "bake" {
        super::fixture::bake::render(&mut eng, dir, device);
        return;
    }

    for (name, format) in [("oracle.exr", "OPEN_EXR"), ("oracle.png", "PNG")] {
        let out = dir.join(name);
        handlers
            .dispatch(
                "render.frame",
                &json!({
                    "path": out,
                    "file_format": format,
                    "width": 512,
                    "height": 512,
                    "samples": samples,
                    "attach": "none",
                }),
                &mut eng,
                &mut state,
                &mut config,
                &specs,
            )
            .unwrap_or_else(|e| panic!("oracle render.frame({}): {e:?}", out.display()));
    }
}