//! Adopts Blender 5.3.0's official Cycles render regression suite (`tests/files/render/*`)
//! using the exact same `.blend` inputs, `cycles_renders/*.png` references, blocklists, and
//! `oiiotool --fail <threshold> --failpercent <percent> --diff` thresholds from
//! `tests/python/cycles_render_tests.py` and `tests/python/modules/render_report.py`.
//!
//! Runs when `BA_BLENDER_TESTS_DIR` is set (or `~/src/blender/tests/files/render` exists and
//! `BA_RUN_BLENDER_CYCLES_REGRESSION=1` is set). Supports `BA_CYCLES_REGRESSION_CATS=cat1,cat2`
//! for sharded execution and `BA_CYCLES_REGRESSION_DEVICE=CPU|CUDA|OPTIX|METAL` (default `CPU`).

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::json;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Exact headless Cycles categories from Blender's `tests/python/CMakeLists.txt:949-1052`.
/// Excluded by Blender itself:
/// - `guiding`: disabled in CMakeLists.txt ("Disabled until new OpenPGL version with deterministic results").
/// - `grease_pencil`: gated on `WITH_GPU_RENDER_TESTS` (requires interactive GPU/DRW context).
/// - `opengl`: not in `_cycles_render_tests` (OpenGL viewport suite).
///
/// `denoise_animation` is included: Blender's CMakeLists adds it with OIDN, and the four cases
/// (`denoise`, `denoise_multipart`, `merge`, `merge_denoise`) each have a .blend and reference
/// PNG. Omitting them was an unrecorded loss, not a stock exclusion.
const HEADLESS_CATEGORIES: &[&str] = &[
    "attributes",
    "bake",
    "bake_raytrace",
    "bsdf",
    "camera",
    "colorspace",
    "denoise",
    "denoise_animation",
    "displacement",
    "gsplat",
    "hair",
    "image_colorspace",
    "image_data_types",
    "image_mapping",
    "image_mipmap",
    "image_texture_limit",
    "instancing",
    "integrator",
    "light",
    "light_group",
    "light_linking",
    "lightprobe",
    "mesh",
    "motion_blur",
    "node_inlining",
    "openvdb",
    "osl",
    "pointcloud",
    "principled_bsdf",
    "raycast",
    "render_layer",
    "reports",
    "shader",
    "shadow",
    "shadow_catcher",
    "sss",
    "texture",
    "transparency",
    "updates",
    "volume",
];

/// Exact `BLOCKLIST_ALL` from `tests/python/cycles_render_tests.py:13-32`.
const BLOCKLIST_GPU_PREFIXES: &[&str] = &["principled_hair_", "transparent_shadow_hair", "guiding"];

const BLOCKLIST_GPU: &[&str] = &[
    "glass_mix_40964.blend",
    "filter_glossy_refraction_45609.blend",
    "bevel_mblur.blend",
    "denoise_hair.blend",
    "hair_basemesh_intercept.blend",
    "hair_instancer_uv.blend",
    "hair_info.blend",
    "hair_particle_random.blend",
    "hair_transmission.blend",
    "microfacet_hair_orientation.blend",
    "instance_types.blend",
    "shadow_link_emissive_curves_points.blend",
    "sobol_uniform_41143.blend",
    "visibility_particles.blend",
];

const BLOCKLIST_OPTIX: &[&str] = &["big_triangles_50164.blend", "big_plane_43865.blend"];

const BLOCKLIST_ALL: &[&str] = &[
    "hair_geom_reflection.blend",
    "hair_geom_transmission.blend",
    "hair_instancer_uv.blend",
    "principled_hair_directcoloring.blend",
    "visibility_particles.blend",
    "many_lights.blend",
    "raytrace_backface_on.blend",
    "raytrace_backface_off.blend",
    "camera_depth_of_field_jittered.blend",
    "shadow_resolution.blend",
    "shadow_min_pool_size.blend",
    "shadow_resolution_scale.blend",
    "shader_to_rgb_transparent.blend",
    "subsurface_shader_to_rgb.blend",
    "lightprobe_planar.blend",
];

/// Exact per-category thresholds from `tests/python/cycles_render_tests.py:345-369`
/// and `tests/python/modules/render_report.py:319-320`.
fn category_thresholds(cat: &str) -> (f64, f64) {
    let mut threshold = 0.016;
    let mut percent = 1.0;
    if matches!(cat, "motion_blur" | "integrator" | "displacement") {
        threshold = 0.032;
    }
    if matches!(cat, "shadow_catcher" | "light") {
        threshold = 0.038;
    }
    if matches!(cat, "light" | "camera") {
        threshold = 0.02;
        percent = 4.0;
    }
    if matches!(cat, "volume" | "openvdb") {
        threshold = 0.048;
        percent = 3.0;
    }
    if cat == "colorspace" {
        threshold = 0.05;
    }
    if cat == "gsplat" {
        threshold = 0.05;
        percent = 4.0;
    }
    (threshold, percent)
}

fn find_oiiotool() -> PathBuf {
    if let Some(p) = std::env::var_os("BA_OIIOTOOL") {
        return PathBuf::from(p);
    }
    let home = std::env::var("HOME").unwrap_or_default();
    for cand in [
        format!("{home}/src/blender/lib/linux_x64/openimageio/bin/oiiotool"),
        format!("{home}/src/blender/lib/macos_arm64/openimageio/bin/oiiotool"),
        "/usr/bin/oiiotool".to_string(),
    ] {
        let p = PathBuf::from(cand);
        if p.is_file() {
            return p;
        }
    }
    PathBuf::from("oiiotool")
}

fn oiiotool_diff(
    oiiotool: &Path,
    ref_img: &Path,
    out_img: &Path,
    threshold: f64,
    percent: f64,
) -> std::result::Result<(), String> {
    let out = Command::new(oiiotool)
        .args([
            ref_img.to_str().unwrap(),
            out_img.to_str().unwrap(),
            "--fail",
            &threshold.to_string(),
            "--failpercent",
            &percent.to_string(),
            "--diff",
        ])
        .output()
        .map_err(|e| format!("oiiotool spawn failed: {e}"))?;
    if out.status.success() {
        Ok(())
    } else {
        let combined = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let summary: Vec<&str> = combined
            .lines()
            .filter(|l| {
                l.contains("Max error")
                    || l.contains("over")
                    || l.contains("FAIL")
                    || l.contains("ERROR")
            })
            .collect();
        Err(if summary.is_empty() {
            combined.trim().to_string()
        } else {
            summary.join(" | ")
        })
    }
}

#[derive(Default)]
struct SuiteCounts {
    found: usize,
    blocklisted: usize,
    no_ref: usize,
    run: usize,
    passed: usize,
    failed: Vec<String>,
}

#[allow(clippy::too_many_arguments)]
fn run_one_blend(
    cat: &str,
    blend: &Path,
    ref_img: &Path,
    out_img: &Path,
    oiiotool: &Path,
    device: &str,
    extra_js: Option<&str>,
    handlers: &HandlerRegistry,
    eng: &mut NativeEngine,
    state: &mut SessionState,
    cfg: &mut BaConfig,
    specs: &SpecRegistry,
) -> std::result::Result<(), String> {
    let _ = std::fs::remove_file(out_img);

    handlers
        .dispatch(
            "session.open",
            &json!({"path": blend.to_str().unwrap()}),
            eng,
            state,
            cfg,
            specs,
        )
        .map_err(|e| format!("session.open failed: {e:?}"))?;

    // Match cycles_render_tests.py: set engine CYCLES, PNG output, frame 1, optional extra JS
    let mut setup = format!(
        // A denoise_animation .blend saves media_type MULTI_LAYER_IMAGE; PNG is only offered by
        // the image media type, so select it before asking for PNG.
        "for (const sc of D.scenes) {{ sc.render.engine = 'CYCLES'; sc.cycles.device = {}; }}\nC.scene.render.image_settings.media_type = 'IMAGE';\nC.scene.render.image_settings.file_format = 'PNG';\nC.scene.render.filepath = {:?};\nC.scene.frame_set(1);\n",
        if device == "CPU" { "'CPU'" } else { "'GPU'" },
        out_img.to_str().unwrap()
    );
    if device == "CPU" {
        setup.push_str("C.scene.cycles.device = 'CPU';\n");
    } else {
        setup.push_str("C.scene.cycles.device = 'GPU';\n");
    }
    if let Some(js) = extra_js {
        setup.push_str(js);
        setup.push('\n');
    }
    setup.push_str("return true;");
    handlers
        .dispatch(
            "script.run",
            &json!({"code": setup}),
            eng,
            state,
            cfg,
            specs,
        )
        .map_err(|e| format!("setup script failed: {e:?}"))?;

    if cat.starts_with("bake") {
        // Exact port of `tests/files/render/util/render_bake.py`: runs Cycles bake in-process and
        // reads `bake_result.pixels` directly as raw f32 via `NativeEngine::image_pixels`
        // (zero JS loop / zero JSON), then compares float-for-float against stock Blender 5.3.0.
        let bake_js = r#"
const sc = C.scene;
const cscene = sc.cycles;
for (const mat of D.materials) {
  const nt = mat.node_tree;
  if (nt) {
    for (const node of nt.nodes) {
      node.select = node.show_texture;
    }
  }
}
if (sc.render.bake.target === 'VERTEX_COLORS') {
  await bpy.ops.object.bake({type: cscene.bake_type});
  sc.render.bake.target = 'IMAGE_TEXTURES';
  cscene.bake_type = 'COMBINED';
}
if (sc.render.bake.use_multires) {
  await bpy.ops.object.bake_image();
} else {
  await bpy.ops.object.bake({type: cscene.bake_type});
}
return true;
"#;
        handlers
            .dispatch(
                "script.run",
                &json!({"code": bake_js}),
                eng,
                state,
                cfg,
                specs,
            )
            .map_err(|e| format!("bake script failed: {e:?}"))?;

        // Read `bpy.data.images["bake_result"].pixels` directly into a Rust Vec<u8> (f32 LE).
        let ours_bytes: Vec<u8> = {
            let img_h = eng
                .find(ba_core::dom::Kind::Image, "bake_result")
                .map_err(|e| format!("find bake_result: {e}"))?;
            let pixels = eng
                .image_pixels(img_h)
                .map_err(|e| format!("image_pixels bake_result: {e}"))?;
            bytemuck::cast_slice(&pixels.rgba).to_vec()
        };

        // Run stock Blender 5.3.0 with the exact same bake logic and dump raw f32 binary!
        let stock = std::env::var_os("BA_STOCK_BLENDER")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(std::env::var("HOME").unwrap_or_default()).join("opt/blender/blender")
            });
        if !stock.is_file() {
            return Err(format!(
                "stock Blender required for bake float comparison: {}",
                stock.display()
            ));
        }
        let raw_bin = out_img.with_extension("f32");
        let stock_py = format!(
            r#"
import bpy, array
sc = bpy.context.scene
cscene = sc.cycles
for s in bpy.data.scenes:
    s.render.engine = 'CYCLES'
    s.cycles.device = {dev:?}
image = bpy.data.images["bake_result"]
for mat in bpy.data.materials:
    nt = mat.node_tree
    if nt:
        for node in nt.nodes:
            node.select = node.show_texture
if sc.render.bake.target == 'VERTEX_COLORS':
    bpy.ops.object.bake(type=cscene.bake_type)
    sc.render.bake.target = 'IMAGE_TEXTURES'
    cscene.bake_type = 'COMBINED'
if sc.render.bake.use_multires:
    bpy.ops.object.bake_image()
else:
    bpy.ops.object.bake(type=cscene.bake_type)
arr = array.array('f', image.pixels[:])
with open({bin_path:?}, 'wb') as f:
    arr.tofile(f)
"#,
            dev = if device == "CPU" { "CPU" } else { "GPU" },
            bin_path = raw_bin.to_str().unwrap()
        );
        let st = Command::new(&stock)
            // A stock Blender loads its own libs: cargo test puts our no-Python libusd_ms
            // on LD_LIBRARY_PATH, which must not shadow the binary's own.
            .env_remove("LD_LIBRARY_PATH")
            .env_remove("BLENDER_SYSTEM_RESOURCES")
            .env_remove("BLENDER_SYSTEM_SCRIPTS")
            .env_remove("BLENDER_SYSTEM_DATAFILES")
            .env_remove("OCIO")
            .args([
                "-b",
                "--factory-startup",
                "--enable-autoexec",
                blend.to_str().unwrap(),
                "-E",
                "CYCLES",
                "--python-expr",
                &stock_py,
                "--",
                "--cycles-device",
                device,
            ])
            .output()
            .map_err(|e| format!("spawn stock bake: {e}"))?;
        if !st.status.success() {
            return Err(format!(
                "stock bake failed: {}",
                String::from_utf8_lossy(&st.stderr)
            ));
        }
        let raw_bytes = std::fs::read(&raw_bin).map_err(|e| format!("read stock f32: {e}"))?;
        let _ = std::fs::remove_file(&raw_bin);
        if raw_bytes.len() != ours_bytes.len() {
            return Err(format!(
                "bake pixel byte mismatch: ours={} vs stock={}",
                ours_bytes.len(),
                raw_bytes.len()
            ));
        }
        let (threshold, percent) = category_thresholds(cat);
        let n = ours_bytes.len() / 4;
        let mut over = 0usize;
        let mut max_diff = 0.0f32;
        for i in 0..n {
            let ov = f32::from_le_bytes(ours_bytes[i * 4..i * 4 + 4].try_into().unwrap());
            let sv = f32::from_le_bytes(raw_bytes[i * 4..i * 4 + 4].try_into().unwrap());
            // A NaN compares false to every threshold and would silently pass the check: a
            // non-finite pixel is a broken bake (or a broken comparison), never a match.
            if !ov.is_finite() || !sv.is_finite() {
                return Err(format!(
                    "bake float diff: pixel {i} is not finite: ours={ov} stock={sv}"
                ));
            }
            let d = (ov - sv).abs();
            if d > max_diff {
                max_diff = d;
            }
            if d as f64 > threshold {
                over += 1;
            }
        }
        let pct_over = (over as f64 * 100.0) / (n.max(1) as f64);
        if pct_over > percent {
            return Err(format!(
                "bake float diff: max_err={max_diff:.6}, over={over} ({pct_over:.3}% > {percent}%)"
            ));
        }
        return Ok(());
    } else if cat == "denoise_animation" {
        // Exact port of `tests/files/render/util/render_denoise.py`: merge two sample ranges,
        // denoise the (merged) multilayer EXR, then save the result as the compared PNG.
        let fname = blend
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or_default()
            .to_string();
        let blend_path = blend.to_string_lossy().into_owned();
        let base = out_img.with_extension("");
        let output_exr = format!("{}.output.exr", base.display());
        let merge = fname.contains("merge");
        let input = if merge {
            let input1 = format!("{blend_path}.input1.exr");
            let input2 = format!("{blend_path}.input2.exr");
            let merge_js = format!(
                "await bpy.ops.cycles.merge_images({{input_filepath1: {input1:?}, input_filepath2: {input2:?}, output_filepath: {output_exr:?}}});\n"
            );
            let _ = handlers
                .dispatch(
                    "script.run",
                    &json!({"code": merge_js}),
                    eng,
                    state,
                    cfg,
                    specs,
                )
                .map_err(|e| format!("merge_images failed: {e:?}"))?;
            output_exr.clone()
        } else {
            format!("{blend_path}.input.exr")
        };
        if fname.contains("denoise") {
            let code = format!(
                "await bpy.ops.cycles.denoise_animation({{input_filepath: {input:?}, output_filepath: {output_exr:?}}});\n"
            );
            handlers
                .dispatch("script.run", &json!({"code": code}), eng, state, cfg, specs)
                .map_err(|e| format!("denoise_animation failed: {e:?}"))?;
        }
        // Save the result through stock Blender's `image.save_render` with the scene's own color
        // management, exactly as render_denoise.py does. A caller's script cannot call
        // Image.save_render (it is a file function), and stock is already part of this lane.
        let stock = std::env::var_os("BA_STOCK_BLENDER")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(std::env::var("HOME").unwrap_or_default()).join("opt/blender/blender")
            });
        let py = format!(
            "import bpy\nsc = bpy.context.scene\nsc.render.image_settings.media_type = 'IMAGE'\nsc.render.image_settings.file_format = 'PNG'\nbpy.data.images.load({:?}).save_render({:?}, scene=sc)\n",
            output_exr,
            out_img.to_str().unwrap()
        );
        let status = Command::new(&stock)
            .env_remove("LD_LIBRARY_PATH")
            .env_remove("BLENDER_SYSTEM_RESOURCES")
            .env_remove("BLENDER_SYSTEM_SCRIPTS")
            .env_remove("BLENDER_SYSTEM_DATAFILES")
            .env_remove("OCIO")
            .args([
                "-b",
                blend.to_str().unwrap(),
                "--python-exit-code",
                "1",
                "--python-expr",
                &py,
            ])
            .output()
            .map_err(|e| format!("spawn stock Blender for save_render: {e}"))?;
        if !status.status.success() {
            return Err(format!(
                "saving the image failed: {}",
                String::from_utf8_lossy(&status.stderr)
            ));
        }
        let _ = std::fs::remove_file(&output_exr);
    } else if cat == "updates" {
        // Exact port of `tests/files/render/util/render_updates.py`
        let range = handlers
            .dispatch(
                "script.run",
                &json!({"code": "C.scene.render.use_persistent_data = true; return [C.scene.frame_start, C.scene.frame_end];"}),
                eng,
                state,
                cfg,
                specs,
            )
            .map_err(|e| format!("updates setup failed: {e:?}"))?;
        let fs = range["result"][0].as_i64().unwrap_or(1);
        let fe = range["result"][1].as_i64().unwrap_or(1);
        for f in fs..=fe {
            handlers
                .dispatch(
                    "render.frame",
                    &json!({
                        "path": out_img.to_str().unwrap(),
                        "engine": "CYCLES",
                        // The scene and compute backend were selected above. AUTO preserves
                        // that exact backend; render.frame does not accept OPTIX or METAL.
                        "device": "AUTO",
                        "file_format": "PNG",
                        "frame": f,
                    }),
                    eng,
                    state,
                    cfg,
                    specs,
                )
                .map_err(|e| format!("updates render frame {f} failed: {e:?}"))?;
        }
    } else {
        handlers
            .dispatch(
                "render.frame",
                &json!({
                    "path": out_img.to_str().unwrap(),
                    "engine": "CYCLES",
                    "device": if device == "CPU" { "CPU" } else { "AUTO" },
                    "file_format": "PNG",
                    "frame": 1,
                }),
                eng,
                state,
                cfg,
                specs,
            )
            .map_err(|e| format!("render.frame failed: {e:?}"))?;
    }

    let (threshold, percent) = category_thresholds(cat);
    // Blender 5.3 excludes this shader in BLOCKLIST_OPTIX_OSL_LIMITED:
    // OptiX OSL has no trace(). Still test the GPU against the actual stock
    // GPU render, and require the normal reference PNG on CPU as well.
    if device == "OPTIX"
        && blend
            .file_name()
            .is_some_and(|n| n == "osl_trace_shader.blend")
    {
        let stock =
            crate::support::stock_blender().ok_or("stock Blender required for OptiX OSL")?;
        let pattern = out_img.with_extension("stock-####.png");
        let stock_image = out_img.with_extension("stock-0001.png");
        let output = Command::new(stock)
            .env_remove("LD_LIBRARY_PATH")
            .env_remove("BLENDER_SYSTEM_RESOURCES")
            .env_remove("BLENDER_SYSTEM_SCRIPTS")
            .env_remove("BLENDER_SYSTEM_DATAFILES")
            .env_remove("OCIO")
            .args(["-b", "--factory-startup"])
            .arg(blend)
            .args(["-E", "CYCLES", "-F", "PNG", "-o"])
            .arg(&pattern)
            .args(["-f", "1", "--", "--cycles-device", device])
            .output()
            .map_err(|e| format!("stock OptiX OSL: {e}"))?;
        if !output.status.success() {
            return Err(format!(
                "stock OptiX OSL: {}",
                String::from_utf8_lossy(&output.stderr)
            ));
        }
        oiiotool_diff(oiiotool, &stock_image, out_img, threshold, percent)?;
        return run_one_blend(
            cat,
            blend,
            ref_img,
            &out_img.with_extension("cpu.png"),
            oiiotool,
            "CPU",
            extra_js,
            handlers,
            eng,
            state,
            cfg,
            specs,
        );
    }

    oiiotool_diff(oiiotool, ref_img, out_img, threshold, percent)
}

#[test]
fn blender_cycles_render_regression_suite() {
    if !crate::support::in_fresh_process() {
        return;
    }
    // BA_CYCLES_REGRESSION=1 is the required lane: it both enables the suite and fails when
    // nothing actually executed. BA_REQUIRE_STOCK_CORPUS does the same for a required corpus run.
    let required = std::env::var("BA_CYCLES_REGRESSION").ok().as_deref() == Some("1")
        || std::env::var("BA_REQUIRE_STOCK_CORPUS").ok().as_deref() == Some("1");
    let run_enabled = required
        || std::env::var("BA_RUN_BLENDER_CYCLES_REGRESSION")
            .ok()
            .as_deref()
            == Some("1")
        || std::env::var_os("BA_BLENDER_TESTS_DIR").is_some();
    if !run_enabled {
        eprintln!(
            "skipping: set BA_RUN_BLENDER_CYCLES_REGRESSION=1 to run Blender's full Cycles render regression suite"
        );
        return;
    }

    let test_root = std::env::var_os("BA_BLENDER_TESTS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var("HOME").unwrap_or_default())
                .join("src/blender/tests/files/render")
        });
    assert!(
        test_root.is_dir(),
        "Blender render tests dir not found: {}",
        test_root.display()
    );

    let oiiotool = find_oiiotool();
    let device = std::env::var("BA_CYCLES_REGRESSION_DEVICE").unwrap_or_else(|_| "CPU".into());
    let use_gpu = device != "CPU";

    let selected_cats: Vec<String> = match std::env::var("BA_CYCLES_REGRESSION_CATS") {
        Ok(val) if !val.trim().is_empty() => val.split(',').map(|s| s.trim().to_string()).collect(),
        _ => HEADLESS_CATEGORIES.iter().map(|s| s.to_string()).collect(),
    };

    let mut eng = NativeEngine::init_default(use_gpu).expect("ba_init failed");
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("blender-cycles-regression");
    let mut cfg = BaConfig {
        gpu: if use_gpu {
            ba_protocol::GpuMode::On
        } else {
            ba_protocol::GpuMode::Off
        },
        cycles_device: device.clone(),
        ..BaConfig::default()
    };
    if use_gpu {
        ba_commands::handlers::render::activate_cycles_device(&mut eng, &device)
            .expect("activate_cycles_device");
    }

    let out_dir = std::env::temp_dir().join(format!("ba_cycles_reg_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out_dir);
    std::fs::create_dir_all(&out_dir).expect("mkdir");

    let mut counts = SuiteCounts::default();

    for cat in &selected_cats {
        let cat_dir = test_root.join(cat);
        if !cat_dir.is_dir() {
            continue;
        }
        let mut blends: Vec<PathBuf> = std::fs::read_dir(&cat_dir)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("blend"))
            .collect();
        blends.sort();

        // Standard cycles_renders pass + volume ray_marching + image_{colorspace,mapping} tx pass.
        // For image_colorspace/image_mapping, explicitly disable use_texture_cache on the non-_tx
        // pass so pre-existing blender_tx/ files on disk never bleed into non-_tx renders.
        let base_js = if cat == "image_colorspace" || cat == "image_mapping" {
            Some("C.scene.render.use_texture_cache = false;".to_string())
        } else {
            None
        };
        let mut variants: Vec<(&str, &str, Option<String>)> = vec![("cycles_renders", "", base_js)];
        if cat == "volume" {
            variants.push((
                "cycles_ray_marching_renders",
                "_ray_marching",
                Some("C.scene.cycles.volume_biased = true;".into()),
            ));
        }
        if cat == "image_colorspace" || cat == "image_mapping" {
            let tx_dir = out_dir.join(format!("{cat}_tx_cache"));
            std::fs::create_dir_all(&tx_dir).expect("mkdir tx");
            let _ = std::fs::remove_dir_all(cat_dir.join("textures/blender_tx"));
            let _ = std::fs::remove_dir_all(cat_dir.join("images/blender_tx"));
            variants.push((
                "cycles_tx_renders",
                "_tx",
                Some(
                    "C.scene.render.use_texture_cache = true; C.scene.render.use_auto_generate_texture_cache = true;".to_string()
                ),
            ));
        }

        for (ref_subdir, suffix, extra_js) in &variants {
            let ref_dir = cat_dir.join(ref_subdir);
            if !ref_dir.is_dir() {
                continue;
            }
            for blend in &blends {
                let fname = blend.file_name().unwrap().to_str().unwrap();
                let stem = blend.file_stem().unwrap().to_str().unwrap();
                counts.found += 1;

                let is_blocked = BLOCKLIST_ALL.contains(&fname)
                    || (use_gpu
                        && (BLOCKLIST_GPU.contains(&fname)
                            || BLOCKLIST_GPU_PREFIXES.iter().any(|p| fname.starts_with(p))))
                    || (device == "OPTIX" && BLOCKLIST_OPTIX.contains(&fname));
                if is_blocked {
                    counts.blocklisted += 1;
                    continue;
                }
                let ref_img = ref_dir.join(format!("{stem}.png"));
                if !ref_img.is_file() {
                    counts.no_ref += 1;
                    continue;
                }

                counts.run += 1;
                let out_img = out_dir.join(format!("{cat}_{stem}{suffix}.png"));
                match run_one_blend(
                    cat,
                    blend,
                    &ref_img,
                    &out_img,
                    &oiiotool,
                    &device,
                    extra_js.as_deref(),
                    &handlers,
                    &mut eng,
                    &mut state,
                    &mut cfg,
                    &specs,
                ) {
                    Ok(()) => counts.passed += 1,
                    Err(reason) => {
                        let msg = format!("{cat}/{fname}{suffix}: {reason}");
                        eprintln!("FAIL {msg}");
                        counts.failed.push(msg);
                    }
                }
            }
        }
    }

    // A required lane that executed nothing (missing corpus, a filter that matched no category,
    // or every case blocklisted) is a failure, not a green 0/0.
    if required {
        assert!(
            counts.run > 0,
            "the required Cycles regression lane executed 0 cases (found={} blocklisted={} no_ref={}); check BA_BLENDER_TESTS_DIR={} and BA_CYCLES_REGRESSION_CATS",
            counts.found,
            counts.blocklisted,
            counts.no_ref,
            test_root.display()
        );
        assert!(
            counts.found > 0,
            "the required Cycles corpus under {} offered no .blend files",
            test_root.display()
        );
    }

    eprintln!(
        "CYCLES_REGRESSION_SUMMARY device={device} cats={} found={} blocklisted={} no_ref={} run={} passed={} failed={}",
        selected_cats.len(),
        counts.found,
        counts.blocklisted,
        counts.no_ref,
        counts.run,
        counts.passed,
        counts.failed.len()
    );

    let _ = std::fs::remove_dir_all(&out_dir);

    assert!(
        counts.failed.is_empty(),
        "Blender Cycles regression failures ({}/{}):\n{}",
        counts.failed.len(),
        counts.run,
        counts.failed.join("\n")
    );
}
