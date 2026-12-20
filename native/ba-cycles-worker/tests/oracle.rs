//! Legacy engine oracle for the Phase 3B Cycles worker parity tests.
//!
//! Runs in a fresh child process (one BlenderEngine per process), builds the same
//! fixture through the RNA layer and writes `oracle.exr` (float32) and
//! `oracle.png` (AgX/sRGB display) with the installed render engine.

use blender_sys::BlenderEngine;
use serde_json::json;
use std::path::Path;

fn script(fixture: &str, device: &str, denoise: bool, uv: &[f32], texture: &Path) -> String {
    let device = match device {
        "CPU" => "CPU",
        "OPTIX" | "CUDA" | "METAL" | "HIP" | "ONEAPI" => "GPU",
        other => panic!("unsupported oracle device {other}"),
    };
    let fixture_material = match fixture {
        "cube" | "grid" | "motion" | "volume" | "hair" | "bake" | "lease" => {
            r#"
const bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled');
bsdf.inputs.get('Base Color').default_value = [0.8, 0.8, 0.8, 1.0];
bsdf.inputs.get('Roughness').default_value = 0.5;
nt.links.new(bsdf.outputs.get('BSDF'), out.inputs.get('Surface'));
"#
        }
        "moon" => {
            r#"
const bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled');
const noise = nt.nodes.new('ShaderNodeTexNoise');
noise.noise_dimensions = '3D';
noise.inputs.get('Scale').default_value = 4.0;
noise.inputs.get('Detail').default_value = 2.0;
const ramp = nt.nodes.new('ShaderNodeValToRGB');
ramp.color_ramp.interpolation = 'LINEAR';
ramp.color_ramp.elements[0].position = 0.0;
ramp.color_ramp.elements[0].color = [0.0, 0.0, 0.0, 1.0];
ramp.color_ramp.elements[1].position = 1.0;
ramp.color_ramp.elements[1].color = [1.0, 1.0, 1.0, 1.0];
const bump = nt.nodes.new('ShaderNodeBump');
bump.inputs.get('Strength').default_value = 0.2;
bump.inputs.get('Distance').default_value = 0.1;
nt.links.new(noise.outputs.get('Fac'), ramp.inputs.get('Fac'));
nt.links.new(ramp.outputs.get('Color'), bsdf.inputs.get('Base Color'));
nt.links.new(noise.outputs.get('Fac'), bump.inputs.get('Height'));
nt.links.new(bump.outputs.get('Normal'), bsdf.inputs.get('Normal'));
nt.links.new(bsdf.outputs.get('BSDF'), out.inputs.get('Surface'));
"#
        }
        "plane" => &r#"
const bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled');
const image = D.images.load(__TEXTURE__);
image.colorspace_settings.name = 'sRGB';
const tex = nt.nodes.new('ShaderNodeTexImage');
tex.image = image;
nt.links.new(tex.outputs.get('Color'), bsdf.inputs.get('Base Color'));
nt.links.new(bsdf.outputs.get('BSDF'), out.inputs.get('Surface'));
"#
        .replace(
            "__TEXTURE__",
            &serde_json::to_string(&texture.to_string_lossy()).unwrap(),
        ),
        other => panic!("unknown oracle fixture {other}"),
    };
    let light = if fixture == "moon" {
        r#"
const light = D.objects.get('Light');
light.location = [4.0, 1.0, 6.0];
light.rotation_euler = [0.0, 0.0, 0.0];
light.data.type = 'SUN';
light.data.energy = 3.0;
light.data.angle = 0.0;
light.data.color = [1.0, 1.0, 1.0];
"#
    } else {
        r#"
const light = D.objects.get('Light');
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
const uv_data = me.uv_layers.active.data;
if (uv_data.length !== {expected}) throw new Error('UV corner count mismatch: ' + uv_data.length);
const uv_values = new Float32Array({values});
for (let i = 0; i < {expected}; i++) uv_data[i].uv = [uv_values[2 * i], uv_values[2 * i + 1]];
"#
        )
    };
    r#"
const sc = C.scene;
const cage = D.objects.get('Cube');
const me = cage.data;
__UV__
cage.location = [0.0, 0.0, 0.0];
cage.rotation_euler = [0.0, 0.0, 0.0];
cage.scale = [1.0, 1.0, 1.0];

const cam = D.objects.get('Camera');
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
wt.nodes.clear();
const wbg = wt.nodes.new('ShaderNodeBackground');
wbg.inputs.get('Color').default_value = [0.05, 0.05, 0.05, 1.0];
wbg.inputs.get('Strength').default_value = 1.0;
const wout = wt.nodes.new('ShaderNodeOutputWorld');
wt.links.new(wbg.outputs.get('Background'), wout.inputs.get('Surface'));

const mat = D.materials.new('Oracle');
mat.use_nodes = true;
const nt = mat.node_tree;
nt.nodes.clear();
const out = nt.nodes.new('ShaderNodeOutputMaterial');
__MATERIAL__
me.materials.clear();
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
sc.cycles.denoising_prefilter = 'ACCURATE';
sc.cycles.denoising_input_passes = 'RGB_ALBEDO_NORMAL';
sc.cycles.denoising_use_gpu = false;
sc.cycles.device = '__DEVICE__';
sc.view_settings.view_transform = 'AgX';
sc.view_settings.look = 'None';
sc.view_settings.exposure = 0.0;
sc.view_settings.gamma = 1.0;
sc.display_settings.display_device = 'sRGB';
sc.render.image_settings.file_format = 'PNG';
"#
    .replace("__UV__", &uv_block)
    .replace("__LIGHT__", light)
    .replace("__MATERIAL__", fixture_material)
    .replace("__DENOISE__", if denoise { "true" } else { "false" })
    .replace("__DEVICE__", device)
}

fn render_still(path: &Path, png_compression: i32, samples: i32) -> blender_sys::BaRenderResult {
    use std::ffi::CString;
    let c_path = CString::new(path.to_string_lossy().as_bytes()).unwrap();

    let opts = blender_sys::BaRenderOpts {
        filepath: c_path.as_ptr(),
        engine: c"CYCLES".as_ptr(),
        frame: 1,
        use_frame: 1,
        width: 512,
        height: 512,
        percentage: 100,
        samples,
        simplify_subdiv: -1,
        png_compression,
        write_still: 1,
    };
    let mut result = blender_sys::BaRenderResult::default();
    let rc = unsafe { blender_sys::ba_render_frame(&opts, &mut result) };
    if rc != blender_sys::BA_OK {
        let message = unsafe {
            let ptr = blender_sys::ba_last_error();
            if ptr.is_null() {
                String::from("render_frame failed")
            } else {
                std::ffi::CStr::from_ptr(ptr).to_string_lossy().into_owned()
            }
        };
        panic!("render_frame({}): rc={rc}: {message}", path.display());
    }
    result
}

/// Render one fixture into `dir/oracle.exr` and `dir/oracle.png`.
#[allow(dead_code)]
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
    if fixture == "plane" {
        assert!(
            dir.join("texture.png").is_file(),
            "plane oracle needs {}",
            dir.join("texture.png").display()
        );
    }
    let (xyz, triangles, uv) = super::mesh(fixture);
    assert_eq!(xyz.len() % 3, 0, "mesh positions must be xyz");
    assert_eq!(triangles.len() % 3, 0, "mesh triangles must be triples");
    assert_eq!(uv.len() % 2, 0, "mesh uv must be pairs");
    if !uv.is_empty() {
        assert_eq!(uv.len() / 2, triangles.len(), "uv per triangle corner");
    }

    let eng = BlenderEngine::init_render_worker().expect("BlenderEngine::init_render_worker");
    let device_info = eng
        .cycles_set_device(device)
        .unwrap_or_else(|e| panic!("cycles_set_device({device}): {e}"));
    eprintln!("device {}", device_info.trim());

    let sizes = vec![3i32; triangles.len() / 3];
    eng.mesh_upload("Cube", &xyz, &triangles, &sizes, false)
        .expect("mesh_upload Cube");

    drop((xyz, triangles, sizes));
    let mut script = script(fixture, device, denoise, &uv, &dir.join("texture.png"))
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
    let specs = ba_spec::SpecRegistry::load_all();
    let mut state = ba_commands::SessionState::new("ba-cycles-oracle");
    let mut config = ba_protocol::BaConfig {
        gpu: ba_protocol::GpuMode::Off,
        cycles_device: device.to_string(),
        ..Default::default()
    };
    handlers
        .dispatch(
            "script.run",
            &json!({"code": script, "atomic": false}),
            &eng,
            &mut state,
            &mut config,
            &specs,
        )
        .unwrap_or_else(|e| panic!("oracle scene setup failed: {e:?}"));

    if fixture == "bake" {
        super::fixture::bake::render(&eng, dir, device);
        return;
    }
    let exr = dir.join("oracle.exr");
    eng.rna_set_str("scene.render.image_settings.file_format", "OPEN_EXR")
        .unwrap();
    eng.rna_set_str("scene.render.image_settings.color_depth", "32")
        .unwrap();
    eng.rna_set_str("scene.render.image_settings.color_mode", "RGBA")
        .unwrap();
    render_still(&exr, -1, samples);

    let png = dir.join("oracle.png");
    eng.rna_set_str("scene.render.image_settings.file_format", "PNG")
        .unwrap();
    eng.rna_set_str("scene.render.image_settings.color_depth", "8")
        .unwrap();
    eng.rna_set_str("scene.render.image_settings.color_mode", "RGBA")
        .unwrap();
    render_still(&png, 15, samples);
    drop(eng);
}
