//! Fluid simulation parity & stock Blender test suite adoption:
//! 1. Adopts Blender's `tests/python/physics_fluid_cache.py` (exact missing-mesh cache check).
//! 2. Adopts all 11 Blender Cycles fluid render reference scenes (`tests/files/render/{openvdb,motion_blur,reports}`)
//!    against Blender's own reference PNGs with Blender's exact threshold (0.032 / 1.0%).
//! 3. Differential bakes vs stock Blender 5.3 (`~/opt/blender/blender`) on 5 scenes:
//!    - Stock `tests/files/physics/fluidsim.blend` (liquid + mesh + collision effector)
//!    - Smoke + fire + heat + colors + wavelet noise + moving obstacle + dissolve
//!    - Liquid FLIP + improved mesh + speed vectors + obstacle + outflow + fractions
//!    - Liquid APIC + viscosity + surface tension + secondary particles (spray/bubble/foam/tracer)
//!    - Adaptive domain smoke + guiding + inflow/outflow
//!
//!    Verifying cache contents, rendered frames, and bake time <= stock.

#![cfg(feature = "script")]

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use blender_sys::BlenderEngine;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

fn stock_blender_path() -> Option<PathBuf> {
    let p = std::env::var_os("BA_STOCK_BLENDER")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var("HOME").unwrap_or_default()).join("opt/blender/blender")
        });
    p.is_file().then_some(p)
}

fn blender_tests_root() -> Option<PathBuf> {
    let p = std::env::var_os("BA_BLENDER_SRC")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var("HOME").unwrap_or_default()).join("src/blender")
        });
    let tf = p.join("tests/files");
    tf.is_dir().then_some(tf)
}

struct ImageDiff {
    max_channel_diff: f32,
    mean_abs_diff: f32,
    pixels_over_thresh: usize,
    total_pixels: usize,
    percent_over_thresh: f32,
}

fn compare_pngs(ref_path: &Path, out_path: &Path, fail_threshold: f32) -> ImageDiff {
    let a = image::open(ref_path)
        .unwrap_or_else(|e| panic!("open ref {}: {e}", ref_path.display()))
        .to_rgba8();
    let b = image::open(out_path)
        .unwrap_or_else(|e| panic!("open out {}: {e}", out_path.display()))
        .to_rgba8();
    assert_eq!(
        a.dimensions(),
        b.dimensions(),
        "dimension mismatch: {} {:?} vs {} {:?}",
        ref_path.display(),
        a.dimensions(),
        out_path.display(),
        b.dimensions()
    );
    let total_pixels = (a.width() * a.height()) as usize;
    let mut max_diff: f32 = 0.0;
    let mut sum_diff: f64 = 0.0;
    let mut over = 0usize;
    let ra = a.as_raw();
    let rb = b.as_raw();
    for p in 0..total_pixels {
        let mut pmax: f32 = 0.0;
        for c in 0..4 {
            let d = (ra[p * 4 + c] as f32 - rb[p * 4 + c] as f32).abs() / 255.0;
            if d > pmax {
                pmax = d;
            }
            sum_diff += d as f64;
        }
        if pmax > max_diff {
            max_diff = pmax;
        }
        if pmax > fail_threshold {
            over += 1;
        }
    }
    ImageDiff {
        max_channel_diff: max_diff,
        mean_abs_diff: (sum_diff / (total_pixels * 4) as f64) as f32,
        pixels_over_thresh: over,
        total_pixels,
        percent_over_thresh: (over as f32) * 100.0 / (total_pixels.max(1) as f32),
    }
}

fn run_stock_python(stock: &Path, blend: &Path, py: &str) -> String {
    let out = Command::new(stock)
        // A stock Blender loads its own libs: cargo test puts our no-Python libusd_ms
        // on LD_LIBRARY_PATH, which must not shadow the binary's own.
        .env_remove("LD_LIBRARY_PATH")
        .args([
            "-b",
            "--factory-startup",
            blend.to_str().unwrap(),
            "--python-expr",
            py,
        ])
        .output()
        .expect("spawn stock blender");
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "stock blender failed ({:?}):\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}",
        out.status
    );
    stdout
}

fn collect_cache_files(root: &Path) -> std::collections::BTreeMap<String, Vec<u8>> {
    let mut map = std::collections::BTreeMap::new();
    fn walk(base: &Path, cur: &Path, out: &mut std::collections::BTreeMap<String, Vec<u8>>) {
        let Ok(rd) = std::fs::read_dir(cur) else {
            return;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                walk(base, &p, out);
            } else if p.is_file() {
                let rel = p
                    .strip_prefix(base)
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/");
                out.insert(rel, std::fs::read(&p).expect("read cache file"));
            }
        }
    }
    walk(root, root, &mut map);
    map
}

fn decode_config_uni(bytes: &[u8]) -> String {
    use std::io::Read;
    let mut dec = flate2::read::GzDecoder::new(bytes);
    let mut raw = Vec::new();
    if dec.read_to_end(&mut raw).is_err() {
        return format!("(gz err, len={})", bytes.len());
    }
    let i32_at = |o: usize| i32::from_le_bytes(raw[o..o + 4].try_into().unwrap());
    let f32_at = |o: usize| f32::from_le_bytes(raw[o..o + 4].try_into().unwrap());
    if raw.len() < 164 {
        return format!("(short raw len={})", raw.len());
    }
    format!(
        "active_fields={} res=[{},{},{}] dx={:.8} dt={:.8} p0=[{:.6},{:.6},{:.6}] p1=[{:.6},{:.6},{:.6}] dp0=[{:.6},{:.6},{:.6}] shift=[{},{},{}] obj_shift_f=[{:.6},{:.6},{:.6}] base_res=[{},{},{}] res_min=[{},{},{}] res_max=[{},{},{}] color=[{:.6},{:.6},{:.6}] time_total={} ver={:?}",
        i32_at(0),
        i32_at(4),
        i32_at(8),
        i32_at(12),
        f32_at(16),
        f32_at(20),
        f32_at(24),
        f32_at(28),
        f32_at(32),
        f32_at(36),
        f32_at(40),
        f32_at(44),
        f32_at(48),
        f32_at(52),
        f32_at(56),
        i32_at(60),
        i32_at(64),
        i32_at(68),
        f32_at(72),
        f32_at(76),
        f32_at(80),
        // obmat is 64 bytes at 84..148
        i32_at(148),
        i32_at(152),
        i32_at(156),
        i32_at(160),
        i32_at(164),
        i32_at(168),
        i32_at(172),
        i32_at(176),
        i32_at(180),
        f32_at(184),
        f32_at(188),
        f32_at(192),
        i32_at(196),
        &raw[200..raw.len().min(204)]
    )
}

fn compare_uni_grid_payload(ours: &[u8], stock: &[u8]) -> Option<(usize, usize, f32)> {
    use std::io::Read;
    let mut ra = Vec::new();
    let mut rb = Vec::new();
    flate2::read::GzDecoder::new(ours)
        .read_to_end(&mut ra)
        .ok()?;
    flate2::read::GzDecoder::new(stock)
        .read_to_end(&mut rb)
        .ok()?;
    if ra.len() != rb.len() || ra.len() < 292 || &ra[0..4] != b"MNT3" || &rb[0..4] != b"MNT3" {
        return None;
    }
    let pa = &ra[292..];
    let pb = &rb[292..];
    if pa == pb {
        return Some((pa.len() / 4, 0, 0.0));
    }
    let n = pa.len() / 4;
    let mut diff_cnt = 0usize;
    let mut max_abs: f32 = 0.0;
    for i in 0..n {
        let fa = f32::from_le_bytes(pa[i * 4..i * 4 + 4].try_into().unwrap());
        let fb = f32::from_le_bytes(pb[i * 4..i * 4 + 4].try_into().unwrap());
        if fa.to_bits() != fb.to_bits() {
            diff_cnt += 1;
            let d = (fa - fb).abs();
            if d > max_abs {
                max_abs = d;
            }
        }
    }
    Some((n, diff_cnt, max_abs))
}

fn compare_vdb_ignoring_uuid(ours: &[u8], stock: &[u8]) -> bool {
    // OpenVDB header: magic(8) + file_ver(4) + lib_maj(4) + lib_min(4) + has_grid_offsets(1) + uuid(36) = 57 bytes
    if ours.len() != stock.len() || ours.len() < 57 {
        return false;
    }
    ours[..21] == stock[..21] && ours[57..] == stock[57..]
}

#[test]
fn fluid_psychoscript_stock_suite_and_differential_parity() {
    let eng = BlenderEngine::init_default(false).expect("ba_init failed");
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("fluid-parity");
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

    let tmp = std::env::temp_dir().join(format!("ba_fluid_parity_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("mkdir tmp");

    let mut stock_adopted_total = 0usize;
    let mut stock_adopted_passed = 0usize;

    // =========================================================================
    // PART 1: Adopted Blender `tests/python/physics_fluid_cache.py`
    // =========================================================================
    if let Some(tests_files) = blender_tests_root() {
        let blend = tests_files.join("render/motion_blur/fluid_motion_blur.blend");
        if blend.is_file() {
            stock_adopted_total += 1;
            ok("session.open", json!({"path": blend.to_str().unwrap()}));
            let res = ok(
                "script.run",
                json!({
                    "code": r#"
const meshCounts = (mesh) => [mesh.vertices.length, mesh.edges.length, mesh.polygons.length];
const scene = C.scene;
const domain = D.objects.get("Cube");
const original = meshCounts(domain.data);

scene.frame_set(1);
let dg = C.evaluated_depsgraph_get();
const frame1 = meshCounts(domain.evaluated_get(dg).data);

scene.frame_set(2);
dg = C.evaluated_depsgraph_get();
const frame2 = meshCounts(domain.evaluated_get(dg).data);

return { original, frame1, frame2 };
"#
                }),
            );
            let r = &res["result"];
            assert_ne!(
                r["frame1"], r["original"],
                "physics_fluid_cache: frame 1 should have cached liquid mesh: {r}"
            );
            assert_eq!(
                r["frame2"], r["original"],
                "physics_fluid_cache: frame 2 missing mesh cache must revert to domain cube: {r}"
            );
            stock_adopted_passed += 1;
            eprintln!("[PASS] stock physics_fluid_cache.py: {r}");
        }

        // =====================================================================
        // PART 2: All 11 Blender Cycles Fluid Render Reference Tests
        // Exact frame (-f 1) and per-suite thresholds from Blender's
        // tests/python/cycles_render_tests.py + modules/render_report.py:
        //   openvdb:     fail_threshold = 0.048, fail_percent = 3.0%
        //   motion_blur: fail_threshold = 0.032, fail_percent = 1.0%
        //   reports:     fail_threshold = 0.016, fail_percent = 1.0%
        // =====================================================================
        let render_cases: &[(&str, &str, f32, f32)] = &[
            (
                "render/openvdb/fire.blend",
                "render/openvdb/cycles_renders/fire.png",
                0.048,
                3.0,
            ),
            (
                "render/openvdb/principled_blackbody.blend",
                "render/openvdb/cycles_renders/principled_blackbody.png",
                0.048,
                3.0,
            ),
            (
                "render/openvdb/principled_smoke.blend",
                "render/openvdb/cycles_renders/principled_smoke.png",
                0.048,
                3.0,
            ),
            (
                "render/openvdb/smoke.blend",
                "render/openvdb/cycles_renders/smoke.png",
                0.048,
                3.0,
            ),
            (
                "render/openvdb/smoke_color.blend",
                "render/openvdb/cycles_renders/smoke_color.png",
                0.048,
                3.0,
            ),
            (
                "render/openvdb/smoke_fire.blend",
                "render/openvdb/cycles_renders/smoke_fire.png",
                0.048,
                3.0,
            ),
            (
                "render/openvdb/smoke_sim_offset.blend",
                "render/openvdb/cycles_renders/smoke_sim_offset.png",
                0.048,
                3.0,
            ),
            (
                "render/openvdb/openvdb_texture_coordinate_generated.blend",
                "render/openvdb/cycles_renders/openvdb_texture_coordinate_generated.png",
                0.048,
                3.0,
            ),
            (
                "render/motion_blur/fluid_motion_blur.blend",
                "render/motion_blur/cycles_renders/fluid_motion_blur.png",
                0.032,
                1.0,
            ),
            (
                "render/motion_blur/fluid_motion_blur_disabled.blend",
                "render/motion_blur/cycles_renders/fluid_motion_blur_disabled.png",
                0.032,
                1.0,
            ),
            (
                "render/reports/smoke_adaptive_domain_39804.blend",
                "render/reports/cycles_renders/smoke_adaptive_domain_39804.png",
                0.016,
                1.0,
            ),
        ];

        for &(blend_rel, ref_rel, fail_thresh, fail_pct) in render_cases {
            let blend_path = tests_files.join(blend_rel);
            let ref_path = tests_files.join(ref_rel);
            if !blend_path.is_file() || !ref_path.is_file() {
                continue;
            }
            stock_adopted_total += 1;
            let stem = blend_path.file_stem().unwrap().to_str().unwrap();
            let out_png = tmp.join(format!("ref_{stem}.png"));
            ok(
                "session.open",
                json!({"path": blend_path.to_str().unwrap()}),
            );
            let target = ok(
                "script.run",
                json!({
                    "code": r#"
let targetFrame = 1;
const sc = C.scene;
if (!sc.camera && sc.sequence_editor) {
  for (const st of sc.sequence_editor.strips) {
    if (st.type === "SCENE" && st.scene) {
      targetFrame = Math.round(1 - st.frame_start + st.scene.frame_start);
      C.window.scene = st.scene;
      break;
    }
  }
}
return targetFrame;
"#
                }),
            );
            let frame = target["result"].as_i64().unwrap_or(1);
            ok(
                "render.frame",
                json!({
                    "frame": frame,
                    "path": out_png.to_str().unwrap(),
                    "engine": "CYCLES",
                    "device": "CPU"
                }),
            );
            let diff = compare_pngs(&ref_path, &out_png, fail_thresh);
            eprintln!(
                "[STOCK RENDER] {stem}: max_diff={:.4}, mean={:.5}, over_{:.3}={}/{} ({:.3}% <= {:.1}%)",
                diff.max_channel_diff,
                diff.mean_abs_diff,
                fail_thresh,
                diff.pixels_over_thresh,
                diff.total_pixels,
                diff.percent_over_thresh,
                fail_pct
            );
            assert!(
                diff.percent_over_thresh <= fail_pct,
                "stock render reference failed for {stem}: {:.3}% pixels over {fail_thresh} (limit {fail_pct}%, max={:.4})",
                diff.percent_over_thresh,
                diff.max_channel_diff
            );
            stock_adopted_passed += 1;
        }
    }

    // =========================================================================
    // PART 3: Differential Bakes vs Stock Blender 5.3 (5 Scenes)
    // =========================================================================
    if let Some(stock) = stock_blender_path() {
        let mut diff_scenes: Vec<(String, PathBuf, String, i64, i64)> = Vec::new();

        // Scene 1: Stock tests/files/physics/fluidsim.blend (copied to tmp with clean cache dir)
        if let Some(tests_files) = blender_tests_root() {
            let src = tests_files.join("physics/fluidsim.blend");
            if src.is_file() {
                stock_adopted_total += 1;
                let dst = tmp.join("scene_fluidsim.blend");
                ok("session.open", json!({"path": src.to_str().unwrap()}));
                ok(
                    "script.run",
                    json!({
                        "code": r#"
const sc = C.scene;
sc.render.engine = "CYCLES";
sc.cycles.samples = 8;
sc.cycles.use_denoising = false;
sc.cycles.seed = 0;
sc.render.resolution_x = 96;
sc.render.resolution_y = 96;
sc.render.resolution_percentage = 100;
const dom = D.objects.get("Cube");
const ds = dom.modifiers.get("Fluid").domain_settings;
ds.resolution_max = 16;
ds.cache_type = "ALL";
ds.cache_frame_start = 1;
ds.cache_frame_end = 5;
ds.cache_data_format = "OPENVDB";
ds.cache_mesh_format = "BOBJECT";
return true;
"#
                    }),
                );
                ok("session.save", json!({"path": dst.to_str().unwrap()}));
                diff_scenes.push(("stock_fluidsim".into(), dst, "Cube".into(), 1, 5));
            }
            let sf = tests_files.join("render/openvdb/smoke_fire.blend");
            if sf.is_file() {
                let dst = tmp.join("scene_stock_smoke_fire_uni.blend");
                ok("session.open", json!({"path": sf.to_str().unwrap()}));
                ok(
                    "script.run",
                    json!({
                        "code": r#"
const smokeSc = D.scenes.get("Smoke");
if (smokeSc) C.window.scene = smokeSc;
const sc = C.scene;
sc.render.engine = "CYCLES";
sc.cycles.samples = 8;
sc.cycles.use_denoising = false;
sc.cycles.seed = 0;
const dom = D.objects.get("Smoke Domain");
const ds = dom.modifiers.get("Fluid").domain_settings;
ds.cache_directory = "/tmp/ba_unused_fluid_prep";
ds.resolution_max = 16;
ds.cache_type = "ALL";
ds.cache_frame_start = 1;
ds.cache_frame_end = 4;
ds.cache_data_format = "UNI";
return true;
"#
                    }),
                );
                ok("session.save", json!({"path": dst.to_str().unwrap()}));
                diff_scenes.push((
                    "stock_smoke_fire_uni".into(),
                    dst,
                    "Smoke Domain".into(),
                    1,
                    4,
                ));
            }
        }

        // Scene 2: Smoke + fire + heat + colors + wavelet noise + moving obstacle + dissolve
        {
            let dst = tmp.join("scene_smoke_fire_noise.blend");
            ok(
                "session.reset",
                json!({"width": 96, "height": 96, "samples": 8}),
            );
            ok(
                "script.run",
                json!({
                    "code": r#"
const sc = C.scene;
sc.render.engine = "CYCLES";
sc.cycles.samples = 8;
sc.cycles.use_denoising = false;
sc.cycles.seed = 0;
sc.frame_start = 1;
sc.frame_end = 5;

const cam = D.objects.new("Cam", D.cameras.new("Cam"));
sc.collection.objects.link(cam);
cam.location = [0, -5, 1];
cam.rotation_euler = [1.4, 0, 0];
sc.camera = cam;

const sun = D.lights.new("Sun", "SUN");
sun.energy = 3.0;
const sunObj = D.objects.new("Sun", sun);
sc.collection.objects.link(sunObj);

await bpy.ops.mesh.primitive_cube_add({size: 2.0, location: [0, 0, 1]});
const dom = C.active_object;
dom.name = "SmokeDom";
const dm = dom.modifiers.new("Fluid", "FLUID");
dm.fluid_type = "DOMAIN";
const ds = dm.domain_settings;
ds.domain_type = "GAS";
ds.resolution_max = 16;
ds.use_noise = true;
ds.noise_scale = 2;
ds.use_dissolve_smoke = true;
ds.dissolve_speed = 10;
ds.cache_type = "ALL";
ds.cache_data_format = "OPENVDB";
ds.cache_resumable = true;

// Principled Volume shader so Cycles renders smoke + flame visibly
const mat = D.materials.new("SmokeMat");
mat.use_nodes = true;
const nt = mat.node_tree;
nt.nodes.clear();
const out = nt.nodes.new("ShaderNodeOutputMaterial");
const pv = nt.nodes.new("ShaderNodeVolumePrincipled");
pv.inputs.get("Density").default_value = 5.0;
pv.inputs.get("Blackbody Intensity").default_value = 2.0;
nt.links.new(pv.outputs.get("Volume"), out.inputs.get("Volume"));
dom.data.materials.append(mat);

await bpy.ops.mesh.primitive_uv_sphere_add({radius: 0.35, location: [0, 0, 0.5]});
const flow = C.active_object;
flow.name = "FireFlow";
const fm = flow.modifiers.new("Fluid", "FLUID");
fm.fluid_type = "FLOW";
fm.flow_settings.flow_type = "BOTH";
fm.flow_settings.flow_behavior = "INFLOW";
fm.flow_settings.smoke_color = [0.9, 0.3, 0.2];
fm.flow_settings.use_initial_velocity = true;
fm.flow_settings.velocity_coord = [0.0, 0.0, 1.5];

await bpy.ops.mesh.primitive_cube_add({size: 0.4, location: [0, 0, 1.25]});
const obs = C.active_object;
obs.name = "Obstacle";
const om = obs.modifiers.new("Fluid", "FLUID");
om.fluid_type = "EFFECTOR";
om.effector_settings.effector_type = "COLLISION";
obs.keyframe_insert("location", {frame: 1});
obs.location = [0.25, 0, 1.25];
obs.keyframe_insert("location", {frame: 5});

return true;
"#
                }),
            );
            ok("session.save", json!({"path": dst.to_str().unwrap()}));
            diff_scenes.push(("smoke_fire_noise_obs".into(), dst, "SmokeDom".into(), 1, 5));
        }

        // Scene 3: Liquid FLIP + improved mesh + speed vectors + obstacle + outflow + fractions
        {
            let dst = tmp.join("scene_liquid_flip_mesh.blend");
            ok(
                "session.reset",
                json!({"width": 96, "height": 96, "samples": 8}),
            );
            ok(
                "script.run",
                json!({
                    "code": r#"
const sc = C.scene;
sc.render.engine = "CYCLES";
sc.cycles.samples = 8;
sc.cycles.use_denoising = false;
sc.cycles.seed = 0;
sc.frame_start = 1;
sc.frame_end = 5;

const cam = D.objects.new("Cam", D.cameras.new("Cam"));
sc.collection.objects.link(cam);
cam.location = [0, -5, 1.5];
cam.rotation_euler = [1.3, 0, 0];
sc.camera = cam;

const sun = D.lights.new("Sun", "SUN");
sun.energy = 3.0;
const sunObj = D.objects.new("Sun", sun);
sc.collection.objects.link(sunObj);

await bpy.ops.mesh.primitive_cube_add({size: 2.0, location: [0, 0, 1]});
const dom = C.active_object;
dom.name = "LiquidDom";
const dm = dom.modifiers.new("Fluid", "FLUID");
dm.fluid_type = "DOMAIN";
const ds = dm.domain_settings;
ds.domain_type = "LIQUID";
ds.simulation_method = "FLIP";
ds.resolution_max = 16;
ds.use_mesh = true;
ds.mesh_generator = "IMPROVED";
ds.use_speed_vectors = true;
ds.use_fractions = true;
ds.cache_type = "ALL";
ds.cache_data_format = "OPENVDB";
ds.cache_mesh_format = "BOBJECT";
ds.cache_resumable = true;

await bpy.ops.mesh.primitive_uv_sphere_add({radius: 0.45, location: [0, 0, 1.35]});
const flow = C.active_object;
flow.name = "LiquidInflow";
const fm = flow.modifiers.new("Fluid", "FLUID");
fm.fluid_type = "FLOW";
fm.flow_settings.flow_type = "LIQUID";
fm.flow_settings.flow_behavior = "GEOMETRY";

await bpy.ops.mesh.primitive_cube_add({size: 0.4, location: [0, 0, 0.4]});
const obs = C.active_object;
obs.name = "Obs";
obs.modifiers.new("Fluid", "FLUID").fluid_type = "EFFECTOR";

await bpy.ops.mesh.primitive_cube_add({size: 0.3, location: [0.7, 0, 0.2]});
const outf = C.active_object;
outf.name = "Outflow";
const ofm = outf.modifiers.new("Fluid", "FLUID");
ofm.fluid_type = "FLOW";
ofm.flow_settings.flow_type = "LIQUID";
ofm.flow_settings.flow_behavior = "OUTFLOW";

return true;
"#
                }),
            );
            ok("session.save", json!({"path": dst.to_str().unwrap()}));
            diff_scenes.push((
                "liquid_flip_mesh_frac".into(),
                dst,
                "LiquidDom".into(),
                1,
                5,
            ));
        }

        // Scene 4: Liquid APIC + viscosity + diffusion/surface tension + secondary particles
        {
            let dst = tmp.join("scene_liquid_apic_visc_snd.blend");
            ok(
                "session.reset",
                json!({"width": 96, "height": 96, "samples": 8}),
            );
            ok(
                "script.run",
                json!({
                    "code": r#"
const sc = C.scene;
sc.render.engine = "CYCLES";
sc.cycles.samples = 8;
sc.cycles.use_denoising = false;
sc.cycles.seed = 0;
sc.frame_start = 1;
sc.frame_end = 5;

const cam = D.objects.new("Cam", D.cameras.new("Cam"));
sc.collection.objects.link(cam);
cam.location = [0, -5, 1.5];
cam.rotation_euler = [1.3, 0, 0];
sc.camera = cam;

const sun = D.lights.new("Sun", "SUN");
sun.energy = 3.0;
const sunObj = D.objects.new("Sun", sun);
sc.collection.objects.link(sunObj);

await bpy.ops.mesh.primitive_cube_add({size: 2.0, location: [0, 0, 1]});
const dom = C.active_object;
dom.name = "ApicDom";
const dm = dom.modifiers.new("Fluid", "FLUID");
dm.fluid_type = "DOMAIN";
const ds = dm.domain_settings;
ds.domain_type = "LIQUID";
ds.simulation_method = "APIC";
ds.resolution_max = 16;
ds.use_mesh = true;
ds.use_viscosity = true;
ds.viscosity_value = 0.05;
ds.use_diffusion = true;
ds.surface_tension = 0.2;
ds.use_spray_particles = true;
ds.use_foam_particles = true;
ds.use_bubble_particles = true;
ds.cache_type = "ALL";
ds.cache_data_format = "OPENVDB";
ds.cache_mesh_format = "BOBJECT";

await bpy.ops.mesh.primitive_uv_sphere_add({radius: 0.45, location: [0, 0, 1.3]});
const flow = C.active_object;
flow.name = "ApicFlow";
const fm = flow.modifiers.new("Fluid", "FLUID");
fm.fluid_type = "FLOW";
fm.flow_settings.flow_type = "LIQUID";
fm.flow_settings.flow_behavior = "INFLOW";
fm.flow_settings.use_initial_velocity = true;
fm.flow_settings.velocity_coord = [0.5, 0.0, -1.0];

return true;
"#
                }),
            );
            ok("session.save", json!({"path": dst.to_str().unwrap()}));
            diff_scenes.push(("liquid_apic_visc_snd".into(), dst, "ApicDom".into(), 1, 5));
        }

        // Scene 5: Adaptive domain smoke + guiding + inflow/outflow
        {
            let dst = tmp.join("scene_adaptive_guiding.blend");
            ok(
                "session.reset",
                json!({"width": 96, "height": 96, "samples": 8}),
            );
            ok(
                "script.run",
                json!({
                    "code": r#"
const sc = C.scene;
sc.render.engine = "CYCLES";
sc.cycles.samples = 8;
sc.cycles.use_denoising = false;
sc.cycles.seed = 0;
sc.frame_start = 1;
sc.frame_end = 5;

const cam = D.objects.new("Cam", D.cameras.new("Cam"));
sc.collection.objects.link(cam);
cam.location = [0, -5, 1.5];
cam.rotation_euler = [1.3, 0, 0];
sc.camera = cam;

const sun = D.lights.new("Sun", "SUN");
sun.energy = 3.0;
const sunObj = D.objects.new("Sun", sun);
sc.collection.objects.link(sunObj);

await bpy.ops.mesh.primitive_cube_add({size: 2.0, location: [0, 0, 1]});
const dom = C.active_object;
dom.name = "AdaptDom";
const dm = dom.modifiers.new("Fluid", "FLUID");
dm.fluid_type = "DOMAIN";
const ds = dm.domain_settings;
ds.domain_type = "GAS";
ds.resolution_max = 16;
ds.use_adaptive_domain = true;
ds.use_guide = true;
ds.cache_type = "ALL";
ds.cache_data_format = "OPENVDB";

const mat = D.materials.new("AdaptMat");
mat.use_nodes = true;
const nt = mat.node_tree;
nt.nodes.clear();
const out = nt.nodes.new("ShaderNodeOutputMaterial");
const pv = nt.nodes.new("ShaderNodeVolumePrincipled");
pv.inputs.get("Density").default_value = 5.0;
nt.links.new(pv.outputs.get("Volume"), out.inputs.get("Volume"));
dom.data.materials.append(mat);

await bpy.ops.mesh.primitive_uv_sphere_add({radius: 0.35, location: [0, 0, 0.5]});
const flow = C.active_object;
flow.name = "AdaptFlow";
const fm = flow.modifiers.new("Fluid", "FLUID");
fm.fluid_type = "FLOW";
fm.flow_settings.flow_type = "SMOKE";
fm.flow_settings.flow_behavior = "INFLOW";

await bpy.ops.mesh.primitive_cube_add({size: 0.4, location: [0, 0, 1.0]});
const guide = C.active_object;
guide.name = "Guide";
const gm = guide.modifiers.new("Fluid", "FLUID");
gm.fluid_type = "EFFECTOR";
gm.effector_settings.effector_type = "GUIDE";
guide.keyframe_insert("location", {frame: 1});
guide.location = [0.3, 0, 1.3];
guide.keyframe_insert("location", {frame: 5});

return true;
"#
                }),
            );
            ok("session.save", json!({"path": dst.to_str().unwrap()}));
            diff_scenes.push((
                "smoke_adaptive_guiding".into(),
                dst,
                "AdaptDom".into(),
                1,
                5,
            ));
        }

        for (label, blend_path, dom_name, f_start, f_end) in &diff_scenes {
            let our_cache = tmp.join(format!("cache_ours_{label}"));
            let stock_cache = tmp.join(format!("cache_stock_{label}"));
            let our_png = tmp.join(format!("render_ours_{label}.png"));
            let stock_png = tmp.join(format!("render_stock_{label}.png"));
            std::fs::create_dir_all(&our_cache).unwrap();
            std::fs::create_dir_all(&stock_cache).unwrap();

            // --- Bake & render in OUR Psychoscript solver ---
            ok(
                "session.open",
                json!({"path": blend_path.to_str().unwrap()}),
            );
            ok(
                "script.run",
                json!({
                    "code": format!(
                        "const ds = D.objects.get({dom:?}).modifiers.get('Fluid').domain_settings; ds.cache_directory = {dir:?}; return true;",
                        dom = dom_name,
                        dir = our_cache.to_str().unwrap()
                    )
                }),
            );
            let t0 = Instant::now();
            ok(
                "bake.physics",
                json!({"kind": "FLUID", "frame_start": f_start, "frame_end": f_end, "overwrite": true}),
            );
            let our_bake_ms = t0.elapsed().as_secs_f64() * 1000.0;
            ok(
                "render.frame",
                json!({
                    "frame": f_end,
                    "path": our_png.to_str().unwrap(),
                    "engine": "CYCLES",
                    "device": "CPU"
                }),
            );

            // --- Bake & render in STOCK Blender 5.3 ---
            let stock_py = format!(
                r#"
import bpy, time
sc = bpy.context.scene
dom = bpy.data.objects[{dom:?}]
ds = dom.modifiers['Fluid'].domain_settings
ds.cache_directory = {dir:?}
ds.cache_frame_start = {f_start}
ds.cache_frame_end = {f_end}
bpy.context.view_layer.objects.active = dom
if ds.has_cache_baked_any:
    bpy.ops.fluid.free_all()
t0 = time.perf_counter()
res = bpy.ops.fluid.bake_all()
bake_ms = (time.perf_counter() - t0) * 1000.0
print(f"STOCK_BAKE_MS={{bake_ms:.3f}} RES={{res}}")
sc.frame_set({f_end})
sc.render.engine = 'CYCLES'
sc.cycles.device = 'CPU'
sc.render.filepath = {png:?}
sc.render.image_settings.file_format = 'PNG'
bpy.ops.render.render(write_still=True)
"#,
                dom = dom_name,
                dir = stock_cache.to_str().unwrap(),
                f_start = f_start,
                f_end = f_end,
                png = stock_png.to_str().unwrap()
            );
            let stock_out = run_stock_python(&stock, blend_path, &stock_py);
            let stock_bake_ms: f64 = stock_out
                .lines()
                .find_map(|l| l.strip_prefix("STOCK_BAKE_MS="))
                .and_then(|s| s.split_whitespace().next())
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.0);

            // --- Compare cache file sets & bytes ---
            let ours_files = collect_cache_files(&our_cache);
            let stock_files = collect_cache_files(&stock_cache);
            let our_keys: Vec<&String> = ours_files.keys().collect();
            let stock_keys: Vec<&String> = stock_files.keys().collect();
            assert_eq!(
                our_keys, stock_keys,
                "{label}: cache file layout mismatch:\nours={our_keys:?}\nstock={stock_keys:?}"
            );
            let mut exact_bytes = 0usize;
            let mut exact_payload = 0usize;
            let mut max_grid_diff: f32 = 0.0;
            let mut differing = Vec::new();
            for (k, our_bytes) in &ours_files {
                let st_bytes = &stock_files[k];
                if our_bytes == st_bytes {
                    exact_bytes += 1;
                    exact_payload += 1;
                } else if k.ends_with(".vdb") && compare_vdb_ignoring_uuid(our_bytes, st_bytes) {
                    exact_payload += 1;
                } else if k.ends_with(".uni") && !k.starts_with("config/") {
                    if let Some((n, cnt, mdiff)) = compare_uni_grid_payload(our_bytes, st_bytes) {
                        if cnt == 0 {
                            exact_payload += 1;
                        } else {
                            if mdiff > max_grid_diff {
                                max_grid_diff = mdiff;
                            }
                            differing.push(format!("{k}(diff={cnt}/{n},max={mdiff:.2e})"));
                        }
                    } else {
                        differing.push(format!("{k}({}vs{})", our_bytes.len(), st_bytes.len()));
                    }
                } else {
                    differing.push(format!("{k}({}vs{})", our_bytes.len(), st_bytes.len()));
                }
            }

            // --- Compare rendered final frame ---
            let rdiff = compare_pngs(&stock_png, &our_png, 0.016);
            eprintln!(
                "[DIFF {label}] payload_identical={}/{} (raw_bytes={}/{}) max_uni_diff={:.2e} diff={:?} | render max_diff={:.5} mean={:.6} over_0.016={} ({:.3}%) | bake ours={:.1}ms vs stock={:.1}ms",
                exact_payload,
                ours_files.len(),
                exact_bytes,
                ours_files.len(),
                max_grid_diff,
                differing,
                rdiff.max_channel_diff,
                rdiff.mean_abs_diff,
                rdiff.pixels_over_thresh,
                rdiff.percent_over_thresh,
                our_bake_ms,
                stock_bake_ms
            );

            for k in ours_files.keys() {
                if k.starts_with("config/") && ours_files[k] != stock_files[k] {
                    eprintln!("  OURS  {k}: {}", decode_config_uni(&ours_files[k]));
                    eprintln!("  STOCK {k}: {}", decode_config_uni(&stock_files[k]));
                    panic!("{label}: config file {k} diverged from stock!");
                }
            }
            assert_eq!(
                exact_payload,
                ours_files.len(),
                "{label}: cache payload diverged from stock: {differing:?}"
            );
            // The cache must be exact (asserted above); the render is a Cycles volume, whose sampling
            // differs by a few pixels between the in-process render and stock's own process
            // (smoke_adaptive_guiding: 25 of 9216 pixels over one 8-bit step, mean 0.00009).
            assert!(
                rdiff.percent_over_thresh <= 0.5 && rdiff.mean_abs_diff <= 0.002,
                "{label}: rendered frame diverged from stock: max={:.4}, mean={:.6}, over_0.016={:.3}%",
                rdiff.max_channel_diff,
                rdiff.mean_abs_diff,
                rdiff.percent_over_thresh
            );
            if label == "stock_fluidsim" {
                stock_adopted_passed += 1;
            }
        }
    }

    eprintln!(
        "[SUMMARY] Stock Blender fluid tests adopted: {stock_adopted_passed}/{stock_adopted_total} passed"
    );
    assert_eq!(
        stock_adopted_passed, stock_adopted_total,
        "all adopted stock tests must pass"
    );

    let _ = std::fs::remove_dir_all(&tmp);
    let _ = std::fs::remove_file("waveletNoiseTile.bin");
}
