//! Adopted Blender 5.3.0 Freestyle GPU render regression tests (Workbench + EEVEE):
//! - All 3 `.blend` files (`freestyle`, `freestyle_stroke_material`, `freestyle_stroke_texture`)
//! - Compared against Blender's own `workbench_renders/*.png` (`fail=0.016`, `failpercent=1.0`)
//!   and `eevee_renders/*.png` (`fail=8/255`, `failpercent=0.5`, exact `eevee_render_tests.py:492-494`).

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use blender_sys::BlenderEngine;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::Command;

const FREESTYLE_SCENES: [&str; 3] = [
    "freestyle",
    "freestyle_stroke_material",
    "freestyle_stroke_texture",
];

fn blender_src_dir() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("BLENDER_SRC_DIR") {
        let p = PathBuf::from(p);
        if p.join("tests/files/render/render_layer").is_dir() {
            return Some(p);
        }
    }
    let home = PathBuf::from(std::env::var("HOME").unwrap_or_default());
    let cand = home.join("src/blender");
    if cand.join("tests/files/render/render_layer").is_dir() {
        return Some(cand);
    }
    None
}

fn find_oiiotool(blender_src: &Path) -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("OIIOTOOL") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    let candidates = [
        blender_src.join("lib/linux_x64/openimageio/bin/oiiotool"),
        blender_src.join("lib/macos_arm64/openimageio/bin/oiiotool"),
        PathBuf::from("oiiotool"),
    ];
    candidates.into_iter().find(|c| c.is_file())
}

fn assert_matches_reference(
    label: &str,
    ref_png: &Path,
    out_png: &Path,
    oiiotool: Option<&Path>,
    fail_threshold: f64,
    fail_percent: f64,
) {
    if let Some(oiio) = oiiotool {
        let out = Command::new(oiio)
            .arg(ref_png)
            .arg(out_png)
            .args([
                "--fail",
                &format!("{fail_threshold}"),
                "--failpercent",
                &format!("{fail_percent}"),
                "--diff",
            ])
            .output()
            .expect("run oiiotool");
        assert!(
            out.status.success(),
            "{label}: oiiotool FAILED against {}:\n{}\n{}",
            ref_png.display(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    } else {
        let a = image::open(ref_png).expect("open ref").to_rgba8();
        let b = image::open(out_png).expect("open out").to_rgba8();
        assert_eq!(a.dimensions(), b.dimensions(), "{label}: dimensions differ");
        let total = (a.width() as usize) * (a.height() as usize);
        let over = a
            .pixels()
            .zip(b.pixels())
            .filter(|(pa, pb)| {
                (0..4).any(|c| ((pa[c] as f64) - (pb[c] as f64)).abs() / 255.0 > fail_threshold)
            })
            .count();
        let pct = (over as f64) * 100.0 / (total as f64);
        assert!(
            pct <= fail_percent,
            "{label}: {over}/{total} px ({pct:.4}% > {fail_percent}%) over {fail_threshold}"
        );
    }
}

/// Exact setup from `tests/python/workbench_render_tests.py:55-68`.
const WORKBENCH_SETUP: &str = r#"
for (const sc of D.scenes) {
    sc.render.engine = 'BLENDER_WORKBENCH';
    sc.display.shading.light = 'STUDIO';
    sc.display.shading.color_type = 'TEXTURE';
    sc.render.hair_type = 'STRIP';
}
return true;
"#;

/// Exact setup from `tests/python/eevee_render_tests.py:194-306`.
const EEVEE_SETUP: &str = r#"
for (const sc of D.scenes) {
    sc.render.engine = 'BLENDER_EEVEE';
    const ee = sc.eevee;
    ee.use_overscan = true;
    ee.overscan_size = 50.0;
    for (const vl of sc.view_layers) vl.eevee.ambient_occlusion_distance = 1;
    ee.light_threshold = 0.001;
    sc.render.hair_type = 'STRIP';
    ee.shadow_step_count = 16;
    ee.shadow_pool_size = '1024';
    ee.volumetric_tile_size = '2';
    ee.volumetric_start = 1.0;
    ee.volumetric_end = 50.0;
    ee.volumetric_samples = 128;
    ee.use_volumetric_shadows = true;
    ee.clamp_volume_indirect = 0.0;
    ee.use_raytracing = true;
    ee.ray_tracing_method = 'SCREEN';
    ee.ray_tracing_options.resolution_scale = '1';
    ee.ray_tracing_options.screen_trace_quality = 1.0;
    ee.ray_tracing_options.screen_trace_thickness = 1.0;
    ee.fast_gi_quality = 0.8;
    ee.gi_cubemap_resolution = '256';
    ee.direct_light_intensity = 1.0;
    ee.indirect_light_intensity = 1.0;
    for (const ob of sc.objects) {
        if (ob.type === 'LIGHT') ob.data.shadow_maximum_resolution = 0.0;
        if (ob.name !== 'Plane' && ob.type !== 'LIGHT') {
            ob.hide_probe_volume = true;
            ob.hide_probe_sphere = true;
        }
        for (const ms of ob.material_slots) {
            if (ms.material) ms.material.thickness_mode = 'SPHERE';
        }
    }
    if (!D.objects.get('Volume_Probe_Baked') && C.mode === 'OBJECT') {
        await bpy.ops.object.lightprobe_add({ type: 'SPHERE', location: [0.0, 0.1, 1.0] });
        const cubemap = C.selected_objects[0];
        cubemap.scale = [5.0, 5.0, 2.0];
        cubemap.data.falloff = 0.0;
        cubemap.data.clip_start = 0.8;
        cubemap.data.influence_distance = 1.2;

        await bpy.ops.object.lightprobe_add({ type: 'VOLUME', location: [0.0, 0.0, 2.0] });
        const grid = C.selected_objects[0];
        grid.scale = [8.0, 4.5, 4.5];
        grid.data.resolution_x = 32;
        grid.data.resolution_y = 16;
        grid.data.resolution_z = 8;
        grid.data.bake_samples = 128;
        grid.data.capture_world = true;
        grid.data.surfel_density = 100;
        grid.data.dilation_threshold = 1.0;
        await bpy.ops.object.lightprobe_cache_bake({ subset: 'ACTIVE' });
    }
}
return true;
"#;

#[test]
fn adopted_blender_freestyle_suite_gpu() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let Some(blender_src) = blender_src_dir() else {
        eprintln!("skipping: BLENDER_SRC_DIR / ~/src/blender tests not found");
        return;
    };
    let oiiotool = find_oiiotool(&blender_src);
    let render_layer_dir = blender_src.join("tests/files/render/render_layer");

    let eng = BlenderEngine::init_default(true).expect("ba_init(gpu=true) failed");
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("freestyle-stock-adoption-gpu");
    let mut cfg = BaConfig {
        gpu: ba_protocol::GpuMode::On,
        ..BaConfig::default()
    };
    let mut ok = |cmd: &str, params: Value| -> Value {
        handlers
            .dispatch(cmd, &params, &eng, &mut state, &mut cfg, &specs)
            .unwrap_or_else(|e| panic!("{cmd} failed: {e:?}"))
    };

    let tmp = std::env::temp_dir().join(format!("ba_frs_adopt_gpu_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("mkdir");

    // Workbench: render_report.py defaults (fail=0.016, failpercent=1.0)
    for scene_name in FREESTYLE_SCENES {
        let blend = render_layer_dir.join(format!("{scene_name}.blend"));
        let ref_png = render_layer_dir
            .join("workbench_renders")
            .join(format!("{scene_name}.png"));
        let out_png = tmp.join(format!("baku_wb_{scene_name}.png"));
        ok("session.open", json!({"path": blend.to_string_lossy()}));
        ok("script.run", json!({"code": WORKBENCH_SETUP}));
        ok(
            "render.frame",
            json!({"frame": 1, "path": out_png.to_string_lossy()}),
        );
        assert!(
            ba_freestyle::last_stroke_count() > 0,
            "wb/{scene_name}: no strokes"
        );
        assert_matches_reference(
            &format!("workbench/{scene_name}"),
            &ref_png,
            &out_png,
            oiiotool.as_deref(),
            0.016,
            1.0,
        );
    }

    // EEVEE: eevee_render_tests.py:492-494 render_layer threshold (fail=8/255, failpercent=0.5)
    for scene_name in FREESTYLE_SCENES {
        let blend = render_layer_dir.join(format!("{scene_name}.blend"));
        let ref_png = render_layer_dir
            .join("eevee_renders")
            .join(format!("{scene_name}.png"));
        let out_png = tmp.join(format!("baku_eevee_{scene_name}.png"));
        ok("session.open", json!({"path": blend.to_string_lossy()}));
        ok("script.run", json!({"code": EEVEE_SETUP}));
        ok(
            "render.frame",
            json!({"frame": 1, "path": out_png.to_string_lossy()}),
        );
        assert!(
            ba_freestyle::last_stroke_count() > 0,
            "eevee/{scene_name}: no strokes"
        );
        assert_matches_reference(
            &format!("eevee/{scene_name}"),
            &ref_png,
            &out_png,
            oiiotool.as_deref(),
            8.0 / 255.0,
            0.5,
        );
    }

    let _ = std::fs::remove_dir_all(&tmp);
}
