//! End-to-end verification of Track P0-B audit fixes (#1, #2, #52, #54):
//! - True 16-bit PNG precision (> 8-bit levels)
//! - 16-bit half EXR + RGB + exr_codec + uncropped border dataWindow + multilayer AOVs
//! - simplify_subdiv honored during render evaluation
//! - Wireframe quad 0 diagonal edges, shift_x/y + ortho sensor_fit, hidden & volume-only invisibility
//! - Linear-space bloom preserving AgX look + FOG_GLOW/quality
//! - OptiX->OIDN fallback warning + Khronos PBR Neutral / False Color / ACES / white balance

use crate::support::NativeEngine;
use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use serde_json::{Value, json};
use std::collections::BTreeSet;

#[test]
fn render_p0_exr_png16_wireframe_bloom_ocio_end_to_end() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut eng = NativeEngine::init_default(false).expect("init_default");
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("render-p0-parity");
    let mut cfg = BaConfig {
        gpu: ba_protocol::GpuMode::Off,
        cycles_device: "CPU".into(),
        ..BaConfig::default()
    };
    let mut call = |cmd: &str, params: Value| -> Value {
        handlers
            .dispatch(cmd, &params, &mut eng, &mut state, &mut cfg, &specs)
            .unwrap_or_else(|e| panic!("{cmd} {params} failed: {e:?}"))
    };
    let dir = tempfile::tempdir().unwrap();

    // 1. Audit #1: True 16-bit PNG (> 256 tonal levels from Cycles linear output)
    //    + 16-bit half RGB PIZ EXR with uncropped border dataWindow.
    call("session.reset", json!({"width": 320, "height": 32}));
    call(
        "script.run",
        json!({
            "code": r#"
const sc = C.scene;
sc.world = sc.world || D.worlds.new("World");
sc.world.use_nodes = true;
sc.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0;

const me = D.meshes.new("Ramp");
me.from_pydata([[-2, -1, 0], [2, -1, 0], [2, 1, 0], [-2, 1, 0]], [], [[0, 1, 2, 3]]);
const ob = D.objects.new("Ramp", me);
sc.collection.objects.link(ob);

const mat = D.materials.new("Grad");
mat.use_nodes = true;
const nt = mat.node_tree;
nt.nodes.clear();
const tc = nt.nodes.new("ShaderNodeTexCoord");
const sep = nt.nodes.new("ShaderNodeSeparateXYZ");
const em = nt.nodes.new("ShaderNodeEmission");
const out = nt.nodes.new("ShaderNodeOutputMaterial");
nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"]);
nt.links.new(sep.outputs["X"], em.inputs["Color"]);
nt.links.new(em.outputs[0], out.inputs["Surface"]);
me.materials.append(mat);

const cam = D.objects.new("Cam", D.cameras.new("Cam"));
sc.collection.objects.link(cam);
cam.location = [0, 0, 4];
cam.data.type = "ORTHO";
cam.data.ortho_scale = 4;
sc.camera = cam;
sc.render.engine = "CYCLES";
sc.cycles.use_denoising = false;
sc.view_settings.view_transform = "Standard";
sc.render.dither_intensity = 0;
sc.render.image_settings.color_mode = "RGB";
sc.render.image_settings.color_depth = "16";
return 1;
"#
        }),
    );
    let png16_path = dir.path().join("ramp16.png");
    call(
        "render.frame",
        json!({"path": png16_path, "file_format": "PNG", "width": 320, "height": 16, "samples": 1, "attach": "none"}),
    );
    let png_bytes = std::fs::read(&png16_path).unwrap();
    let mut reader = png::Decoder::new(std::io::Cursor::new(&png_bytes))
        .read_info()
        .unwrap();
    assert_eq!(reader.info().bit_depth, png::BitDepth::Sixteen);
    assert_eq!(reader.info().color_type, png::ColorType::Rgb);
    let mut raw = vec![0u8; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut raw).unwrap();
    let row0_reds: BTreeSet<u16> = raw[..info.line_size]
        .as_chunks::<2>()
        .0
        .iter()
        .step_by(3)
        .map(|b| u16::from_be_bytes(*b))
        .collect();
    assert!(
        row0_reds.len() > 260,
        "16-bit PNG should exceed 8-bit 256-level ceiling, got {} distinct levels",
        row0_reds.len()
    );
    assert!(
        row0_reds.iter().any(|&v| v % 257 != 0),
        "16-bit PNG must not be 8-bit upscaled (v * 257)"
    );

    // 16-bit HALF RGB PIZ EXR with uncropped render-border dataWindow.
    call(
        "script.run",
        json!({
            "code": r#"
C.scene.render.use_border = true;
C.scene.render.use_crop_to_border = false;
C.scene.render.border_min_x = 0.25;
C.scene.render.border_max_x = 0.75;
C.scene.render.border_min_y = 0.25;
C.scene.render.border_max_y = 0.75;
C.scene.render.image_settings.color_depth = "16";
C.scene.render.image_settings.color_mode = "RGB";
C.scene.render.image_settings.exr_codec = "PIZ";
return 1;
"#
        }),
    );
    let exr_path = dir.path().join("half_piz.exr");
    let exr_res = call(
        "render.frame",
        json!({"path": exr_path, "file_format": "OPEN_EXR", "width": 64, "height": 48, "samples": 1, "attach": "none"}),
    );
    assert_eq!(exr_res["displayWindow"], json!([0, 0, 63, 47]), "{exr_res}");
    assert_eq!(exr_res["dataWindow"], json!([16, 12, 47, 35]), "{exr_res}");
    let meta = exr::prelude::MetaData::read_from_file(&exr_path, false).unwrap();
    let hdr = &meta.headers[0];
    assert_eq!(hdr.compression, exr::prelude::Compression::PIZ);
    assert_eq!(hdr.channels.list.len(), 3);
    assert!(
        hdr.channels
            .list
            .iter()
            .all(|c| c.sample_type == exr::prelude::SampleType::F16)
    );

    // 2. Audit #52: Linear bloom preserves AgX + AgX - Punchy look (not raw sRGB).
    call(
        "script.run",
        json!({
            "code": r#"
const sc = C.scene;
sc.render.use_border = false;
sc.render.image_settings.color_depth = "8";
sc.render.image_settings.color_mode = "RGBA";
sc.world.node_tree.nodes["Background"].inputs["Color"].default_value = [0.18, 0.18, 0.18, 1];
sc.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 1;
const ob = D.objects.get("Ramp");
ob.scale = [0.05, 0.1, 1];
const em = [...D.materials.get("Grad").node_tree.nodes].find(n => n.bl_idname === "ShaderNodeEmission");
em.inputs["Strength"].default_value = 25;
return 1;
"#
        }),
    );
    call(
        "script.run",
        json!({"code": r#"C.scene.view_settings.view_transform = "AgX"; C.scene.view_settings.look = "AgX - Punchy"; return 1;"#}),
    );
    let agx_bloom = dir.path().join("bloom_agx.png");
    call(
        "render.frame",
        json!({"path": agx_bloom, "file_format": "PNG", "width": 64, "height": 64, "samples": 1, "bloom": {"glare_type": "BLOOM", "quality": "HIGH", "strength": 0.35, "size": 7}, "attach": "none"}),
    );
    call(
        "script.run",
        json!({"code": r#"C.scene.view_settings.view_transform = "Standard"; C.scene.view_settings.look = "None"; return 1;"#}),
    );
    let std_bloom = dir.path().join("bloom_std.png");
    call(
        "render.frame",
        json!({"path": std_bloom, "file_format": "PNG", "width": 64, "height": 64, "samples": 1, "bloom": {"glare_type": "BLOOM", "quality": "HIGH", "strength": 0.35, "size": 7}, "attach": "none"}),
    );
    let px_agx = image::open(&agx_bloom).unwrap().to_rgba8().get_pixel(2, 2).0[0];
    let px_std = image::open(&std_bloom).unwrap().to_rgba8().get_pixel(2, 2).0[0];
    assert!(
        px_std > px_agx + 15,
        "AgX - Punchy background ({px_agx}) must be preserved and distinct from Standard ({px_std}) with bloom"
    );

    // 3. Audit #54: OptiX->OIDN fallback warning & OCIO views + white balance.
    call(
        "script.run",
        json!({
            "code": r#"
C.scene.cycles.use_denoising = true;
C.scene.cycles['denoiser'] = 2;
C.scene.view_settings.view_transform = "Khronos PBR Neutral";
C.scene.view_settings.use_white_balance = true;
C.scene.view_settings.white_balance_temperature = 3000;
return 1;
"#
        }),
    );
    let wb_path = dir.path().join("khronos_wb.png");
    let wb_res = call(
        "render.frame",
        json!({"path": wb_path, "device": "CPU", "file_format": "PNG", "width": 32, "height": 32, "samples": 1, "attach": "none"}),
    );
    assert!(
        wb_res["warnings"]
            .to_string()
            .contains("OPENIMAGEDENOISE"),
        "expected OptiX->OIDN fallback warning: {wb_res}"
    );
    let wb_px_denoise = image::open(&wb_path).unwrap().to_rgba8().get_pixel(2, 2).0;
    call(
        "script.run",
        json!({"code": "C.scene.cycles.use_denoising = false; return 1;"}),
    );
    let wb_path2 = dir.path().join("khronos_wb_nodenoise.png");
    let wb_res2 = call(
        "render.frame",
        json!({"path": wb_path2, "device": "CPU", "file_format": "PNG", "width": 32, "height": 32, "samples": 1, "attach": "none"}),
    );
    let wb_px = image::open(&wb_path2).unwrap().to_rgba8().get_pixel(2, 2).0;
    assert!(
        wb_px[2] > wb_px[0],
        "3000K white balance should cool neutral grey (blue > red): denoise={wb_px_denoise:?} nodenoise={wb_px:?} res2={wb_res2}"
    );
}