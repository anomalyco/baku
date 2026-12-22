//! GPU correctness regression suite for persistent render engine / depsgraph reuse.
//!
//! For EVERY mutation kind (custom prop driving a driver, keys,
//! F-curve modifier, object transform, modifier property, material socket,
//! node link, frame change, a binding edit, plus an optional external production scene
//! with custom-property controls, see `ExternalScene`), this test verifies:
//!   1. The warm render after the mutation ACTUALLY changes visually relative to before.
//!   2. The warm render matches a fresh cold render (re-opened from disk in the
//!      same directory, dropping all persistent render data) within tiny tolerance.
//!   3. Parallel GPU material preparation is deterministic across runs.
//!
//! Several mutation kinds are keys or F-curve modifiers, written through the bpy binding, so
//! this suite needs the `script` feature (ba-daemon's default).
//!
//! Run with: `cargo test -p ba-commands --test gpu_persistent_correctness -- --ignored --nocapture`

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

use crate::support;
use support::key_two_interp;

/// An optional external .blend for section 10, configured through the environment:
///
/// - `BA_TEST_SCENE`: path of the .blend (section 10 is skipped when unset or missing)
/// - `BA_TEST_SCENE_CONTROL`: object holding the custom-property controls
/// - `BA_TEST_SCENE_KEY_PROPS`: comma-separated properties keyed to 0 (CONSTANT) around the frame
/// - `BA_TEST_SCENE_PY_PROP`: optional property set to 25 through the binding, then keyed
/// - `BA_TEST_SCENE_FRAME`: frame to render (default 100)
struct ExternalScene {
    path: PathBuf,
    control: String,
    key_props: Vec<String>,
    py_prop: Option<String>,
    frame: i32,
}

impl ExternalScene {
    fn from_env() -> Option<Self> {
        let var = |name: &str| std::env::var(name).ok().filter(|v| !v.trim().is_empty());
        let path = PathBuf::from(var("BA_TEST_SCENE")?);
        if !path.is_file() {
            eprintln!(
                "BA_TEST_SCENE {} not found; skipping section 10",
                path.display()
            );
            return None;
        }
        let Some(control) = var("BA_TEST_SCENE_CONTROL") else {
            eprintln!("BA_TEST_SCENE_CONTROL unset; skipping section 10");
            return None;
        };
        let key_props: Vec<String> = var("BA_TEST_SCENE_KEY_PROPS")
            .unwrap_or_default()
            .split(',')
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty())
            .collect();
        if key_props.is_empty() {
            eprintln!("BA_TEST_SCENE_KEY_PROPS unset; skipping section 10");
            return None;
        }
        Some(Self {
            path,
            control,
            key_props,
            py_prop: var("BA_TEST_SCENE_PY_PROP"),
            frame: var("BA_TEST_SCENE_FRAME")
                .and_then(|f| f.parse().ok())
                .unwrap_or(100),
        })
    }
}

fn read_png_rgb(path: &Path) -> (u32, u32, Vec<u8>) {
    let img = image::open(path)
        .unwrap_or_else(|e| panic!("failed to open {}: {e}", path.display()))
        .to_rgb8();
    let (w, h) = img.dimensions();
    (w, h, img.into_raw())
}

#[derive(Debug, Clone, Copy)]
struct PixelDiff {
    max_channel: u8,
    mean_channel: f64,
    pct_gt2: f64,
}

fn compare_png(a_path: &Path, b_path: &Path) -> PixelDiff {
    let (w1, h1, a) = read_png_rgb(a_path);
    let (w2, h2, b) = read_png_rgb(b_path);
    assert_eq!((w1, h1), (w2, h2), "image dimensions differ");
    let n_px = (w1 as usize) * (h1 as usize);
    let mut max_ch = 0u8;
    let mut sum_ch = 0u64;
    let mut gt2 = 0usize;
    for i in (0..a.len()).step_by(3) {
        let d0 = a[i].abs_diff(b[i]);
        let d1 = a[i + 1].abs_diff(b[i + 1]);
        let d2 = a[i + 2].abs_diff(b[i + 2]);
        let m = d0.max(d1).max(d2);
        if m > max_ch {
            max_ch = m;
        }
        sum_ch += (d0 as u64) + (d1 as u64) + (d2 as u64);
        if m > 2 {
            gt2 += 1;
        }
    }
    PixelDiff {
        max_channel: max_ch,
        mean_channel: sum_ch as f64 / (n_px as f64 * 3.0),
        pct_gt2: gt2 as f64 / n_px as f64 * 100.0,
    }
}

struct Harness {
    eng: NativeEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
    dir: PathBuf,
}

impl Harness {
    fn new(tag: &str) -> Self {
        let eng = NativeEngine::init_default(true).expect("ba_init(gpu=true)");
        let dir = std::env::temp_dir().join(format!("ba_gpu_persist_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir test dir");
        let cfg = BaConfig {
            gpu: ba_protocol::GpuMode::On,
            ..BaConfig::default()
        };
        Self {
            eng,
            handlers: HandlerRegistry::new(),
            specs: SpecRegistry::load_all(),
            state: SessionState::new(tag),
            cfg,
            dir,
        }
    }

    fn ok(&mut self, cmd: &str, params: Value) -> Value {
        self.handlers
            .dispatch(
                cmd,
                &params,
                &mut self.eng,
                &mut self.state,
                &mut self.cfg,
                &self.specs,
            )
            .unwrap_or_else(|e| panic!("{cmd} failed: {e:?}"))
    }

    fn render_to(&mut self, name: &str, frame: i32, w: i32, h: i32) -> PathBuf {
        let path = self.dir.join(format!("{name}.png"));
        self.ok(
            "render.frame",
            json!({
                "frame": frame,
                "width": w,
                "height": h,
                "samples": 4,
                "path": path.to_string_lossy(),
            }),
        );
        path
    }

    /// Save the current scene into `save_dir`, reload it (which drops all
    /// persistent render data), render the same frame cold, and return the path.
    fn render_cold_copy(
        &mut self,
        save_dir: &Path,
        name: &str,
        frame: i32,
        w: i32,
        h: i32,
    ) -> PathBuf {
        let blend = save_dir.join(format!(
            "_ba_cold_check_{}_{name}.blend",
            std::process::id()
        ));
        self.ok(
            "session.save",
            json!({"path": blend.to_string_lossy(), "copy": true}),
        );
        self.ok("session.open", json!({"path": blend.to_string_lossy()}));
        let cold_png = self.render_to(&format!("{name}_cold"), frame, w, h);
        let _ = std::fs::remove_file(&blend);
        cold_png
    }

    fn verify_mutation(
        &mut self,
        label: &str,
        before_png: &Path,
        frame: i32,
        w: i32,
        h: i32,
    ) -> PathBuf {
        let warm_png = self.render_to(&format!("{label}_warm"), frame, w, h);
        let vs_before = compare_png(before_png, &warm_png);
        assert!(
            vs_before.pct_gt2 > 0.25,
            "[{label}] warm render did NOT visibly change vs before! diff={vs_before:?}"
        );
        let dir = self.dir.clone();
        let cold_png = self.render_cold_copy(&dir, label, frame, w, h);
        let vs_cold = compare_png(&warm_png, &cold_png);
        eprintln!(
            "PERSIST_MATRIX {:24} | vs_before: >2={:6.2}% mean={:6.2} | warm_vs_cold: max={:3}/255 mean={:.4} >2={:.3}%",
            label,
            vs_before.pct_gt2,
            vs_before.mean_channel,
            vs_cold.max_channel,
            vs_cold.mean_channel,
            vs_cold.pct_gt2
        );
        assert!(
            vs_cold.max_channel <= 2 && vs_cold.mean_channel < 0.05,
            "[{label}] warm persistent render diverged from cold render! diff={vs_cold:?}"
        );
        warm_png
    }
}

impl Drop for Harness {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

#[test]
#[ignore = "needs GPU; run after training"]
fn persistent_render_matches_cold_across_all_mutation_kinds() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut h = Harness::new("persist_matrix");

    // Build a deterministic lit scene with camera, hero cube, control empty, driver, modifier, material.
    h.ok(
        "session.reset",
        json!({"width": 320, "height": 180, "samples": 4, "fps": 24}),
    );
    h.ok(
        "script.run",
        json!({"code": r#"
const sc = C.scene;
const look = (ob, at) => {
  const d = Vector(at).sub(ob.location);
  const back = d.mul(-1 / d.length);
  const right = Vector([0, 0, 1]).cross(back).normalized();
  const up = back.cross(right);
  ob.rotation_euler = Matrix([[right.x, up.x, back.x], [right.y, up.y, back.y], [right.z, up.z, back.z]]).to_euler('XYZ').toArray();
};
const cam = D.objects.new('Cam', D.cameras.new('Cam'));
sc.collection.objects.link(cam);
cam.location = [0.0, -6.0, 1.5];
look(cam, [0.0, 0.0, 0.5]);
cam.data.lens = 45.0;
sc.camera = cam;
const key = D.lights.new('Key', 'AREA');
const keyObject = D.objects.new('Key', key);
sc.collection.objects.link(keyObject);
key.energy = 600.0;
keyObject.location = [3.0, -3.0, 4.0];
if (!sc.world) sc.world = D.worlds.new('World');
sc.world.use_nodes = true;
const background = sc.world.node_tree.nodes.get('Background');
background.inputs.get('Color').default_value = [0.08, 0.09, 0.12, 1];
background.inputs.get('Strength').default_value = 1.0;
await bpy.ops.mesh.primitive_cube_add({size: 2});
C.active_object.name = 'Hero';
const hero = D.objects.get('Hero');
const material = D.materials.new('HeroMat');
material.use_nodes = true;
const principled = material.node_tree.nodes.get('Principled BSDF');
principled.inputs.get('Base Color').default_value = [0.8, 0.2, 0.15, 1];
principled.inputs.get('Roughness').default_value = 0.4;
hero.data.materials.append(material);
const displace = hero.modifiers.new('Disp', 'DISPLACE');
displace.strength = 0.0;
const control = D.objects.new('CTRL', null);
sc.collection.objects.link(control);
control['lift'] = 0.0;
control.id_properties_ui('lift').update({min: -3.0, max: 3.0, default: 0.0});
const drive = hero.driver_add('location', 2);
drive.driver.type = 'SCRIPTED';
drive.driver.expression = 'v';
const variable = drive.driver.variables.new();
variable.name = 'v';
variable.type = 'SINGLE_PROP';
variable.targets[0].id = control;
variable.targets[0].data_path = '["lift"]';
return true;
"#}),
    );

    // Baseline render (populates persistent EEVEE engine & render depsgraph).
    let base = h.render_to("00_base", 1, 320, 180);
    // Unchanged repeat must be bit-identical!
    let repeat = h.render_to("00_repeat", 1, 320, 180);
    let rep_diff = compare_png(&base, &repeat);
    assert_eq!(
        rep_diff.max_channel, 0,
        "unchanged repeat must be bit-exact"
    );

    // 1. Custom prop driving a driver (a binding write to CTRL["lift"]).
    h.ok(
        "script.run",
        json!({"code": "D.objects.get('CTRL')['lift'] = 1.25; return true;"}),
    );
    let after_cp = h.verify_mutation("01_custom_prop_driver", &base, 1, 320, 180);

    // 2. Keys on the driving control CTRL["lift"], written through the bpy binding.
    let before_kf = h.render_to("02_before_kf", 10, 320, 180);
    h.ok(
        "script.run",
        key_two_interp(
            "CTRL",
            "[\"lift\"]",
            0,
            [(1.0, 0.0), (10.0, -1.1)],
            "CONSTANT",
        ),
    );
    let _after_kf = h.verify_mutation("02_keyframe_driver", &before_kf, 10, 320, 180);

    // 3. An additive GENERATOR F-curve modifier on that curve, likewise.
    let before_fmod = h.render_to("03_before_fmod", 10, 320, 180);
    h.ok(
        "script.run",
        json!({"code": "const ob = D.objects.get('CTRL')\n\
             const fc = ob.animation_data.action.fcurve_ensure_for_datablock(ob, '[\"lift\"]', {index: 0})\n\
             const m = fc.modifiers.new('GENERATOR')\n\
             m.use_additive = true\n\
             m.poly_order = 1\n\
             fc.update()"}),
    );
    let _after_fmod = h.verify_mutation("03_fcurve_modifier", &before_fmod, 10, 320, 180);

    // 4. Frame change (frame 10 -> frame 1, different keyed value + generator).
    let before_frame = h.render_to("04_before_frame", 10, 320, 180);
    let _after_frame = h.verify_mutation("04_frame_change", &before_frame, 1, 320, 180);

    // 5. Object transform (move Hero along X; its Z stays with the driver).
    let before_xform = h.render_to("05_before_xform", 1, 320, 180);
    h.ok(
        "script.run",
        json!({"code": "const hero = D.objects.get('Hero');\n\
             hero.location[0] = 1.4;\n\
             hero.location[1] = 0.0;\n\
             hero.rotation_euler[2] = 35 * Math.PI / 180;\n\
             return true;"}),
    );
    let _after_xform = h.verify_mutation("05_transform", &before_xform, 1, 320, 180);

    // 6. Modifier property (change Displace strength from 0.0 -> 0.85).
    let before_mod = h.render_to("06_before_mod", 1, 320, 180);
    h.ok(
        "script.run",
        json!({"code": "D.objects.get('Hero').modifiers.get('Disp').strength = 0.85; return true;"}),
    );
    let _after_mod = h.verify_mutation("06_modifier_prop", &before_mod, 1, 320, 180);

    // 7. Material socket (change Base Color to bright cyan).
    let before_mat = h.render_to("07_before_mat", 1, 320, 180);
    h.ok(
        "script.run",
        json!({"code": "const principled = D.materials.get('HeroMat').node_tree.nodes.get('Principled BSDF');\n\
             principled.inputs.get('Base Color').default_value = [0.05, 0.9, 0.95, 1];\n\
             principled.inputs.get('Roughness').default_value = 0.15;\n\
             return true;"}),
    );
    let _after_mat = h.verify_mutation("07_material_socket", &before_mat, 1, 320, 180);

    // 8. Node link (wire a high-contrast Checker texture into Principled Base Color).
    let before_link = h.render_to("08_before_link", 1, 320, 180);
    h.ok(
        "script.run",
        json!({"code": r#"
const material = D.materials.get('HeroMat');
const nt = material.node_tree;
nt.nodes.clear();
const checker = nt.nodes.new('ShaderNodeTexChecker');
checker.name = 'Chk';
checker.inputs.get('Scale').default_value = 6.0;
checker.inputs.get('Color1').default_value = [1.0, 0.9, 0.0, 1.0];
checker.inputs.get('Color2').default_value = [0.05, 0.05, 0.15, 1.0];
const principled = nt.nodes.new('ShaderNodeBsdfPrincipled');
principled.name = 'P';
principled.inputs.get('Roughness').default_value = 0.3;
const out = nt.nodes.new('ShaderNodeOutputMaterial');
out.name = 'Out';
nt.links.new(checker.outputs.get('Color'), principled.inputs.get('Base Color'));
nt.links.new(principled.outputs.get('BSDF'), out.inputs.get('Surface'));
return true;
"#}),
    );
    let _after_link = h.verify_mutation("08_node_link", &before_link, 1, 320, 180);

    // 9. An arbitrary edit through the binding (scale Hero and move it).
    let before_py = h.render_to("09_before_py", 1, 320, 180);
    h.ok(
        "script.run",
        json!({"code": "const hero = D.objects.get('Hero');
hero.scale = [1.6, 1.6, 0.5];
hero.location[0] = -1.1;
return true;"}),
    );
    let _after_py = h.verify_mutation("09a_binding_edit", &before_py, 1, 320, 180);

    // 9b. Setting a custom property WITHOUT calling update_tag()
    //     must still refresh drivers on next frame_set / render!
    h.ok(
        "script.run",
        json!({"code": "const control = D.objects.new('Controls_PY', null);\n\
             C.scene.collection.objects.link(control);\n\
             control['shift_x'] = 0.0;\n\
             const hero = D.objects.get('Hero');\n\
             const drive = hero.driver_add('location', 0);\n\
             drive.driver.type = 'SCRIPTED';\n\
             drive.driver.expression = 'v';\n\
             const variable = drive.driver.variables.new();\n\
             variable.name = 'v';\n\
             variable.type = 'SINGLE_PROP';\n\
             variable.targets[0].id = control;\n\
             variable.targets[0].data_path = '[\"shift_x\"]';\n\
             return true;"}),
    );
    let before_py_cp = h.render_to("09b_before_py_cp", 1, 320, 180);
    h.ok(
        "script.run",
        json!({"code": "D.objects.get('Controls_PY')['shift_x'] = 1.6; return true;"}),
    );
    let _after_py_cp = h.verify_mutation("09b_cprop_no_tag", &before_py_cp, 1, 320, 180);
    let _ = after_cp;

    // 10. Optional external-scene repro: a production .blend with animated custom-property
    //     controls (set BA_TEST_SCENE, BA_TEST_SCENE_CONTROL, BA_TEST_SCENE_KEY_PROPS and
    //     optionally BA_TEST_SCENE_PY_PROP / BA_TEST_SCENE_FRAME; see ExternalScene). The
    //     controls must visibly change the frame when keyed to 0 (and the python prop set to 25).
    //     + parallel GPU material prep determinism check.
    if let Some(ext) = ExternalScene::from_env() {
        let frame = ext.frame;
        let tmp_save_dir = h.dir.clone();
        h.ok("session.open", json!({"path": ext.path.to_string_lossy()}));
        let ext_before = h.render_to("10_ext_before", frame, 480, 270);
        let ext_repeat = h.render_to("10_ext_repeat", frame, 480, 270);
        assert_eq!(
            compare_png(&ext_before, &ext_repeat).max_channel,
            0,
            "unchanged external-scene repeat must be bit-exact"
        );
        // Key the controls to 0 around the frame with top-level interpolation="CONSTANT"
        // (also on curves that already carry STEPPED modifiers).
        let keys = json!([
            [frame - 3, 0.0],
            [frame - 1, 0.0],
            [frame + 1, 0.0],
            [frame + 3, 0.0]
        ]);
        // One script keys every listed control property, as a build script would.
        let writes: String = ext
            .key_props
            .iter()
            .map(|p| {
                format!(
                    "key(ob, '[\"{p}\"]', [{}])\n",
                    keys.as_array()
                        .unwrap()
                        .iter()
                        .map(|k| format!("{}, {}", k[0], k[1]))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            })
            .collect();
        h.ok(
            "script.run",
            json!({"code": format!(
                "const ob = D.objects.get({:?})\n\
                 ob.animation_data_create()\n\
                 if (!ob.animation_data.action) ob.animation_data.action = D.actions.new('ExtAnim')\n\
                 function key(ob, path, co) {{\n\
                   const fc = ob.animation_data.action.fcurve_ensure_for_datablock(ob, path, {{index: 0}})\n\
                   fc.keyframe_points.add(co.length / 2)\n\
                   fc.keyframe_points.foreach_set('co', new Float32Array(co))\n\
                   for (const k of fc.keyframe_points) k.interpolation = 'CONSTANT'\n\
                   fc.update()\n\
                 }}\n{writes}",
                ext.control
            )}),
        );
        let ext_warm = h.render_to("10_ext_warm", frame, 480, 270);
        let ext_changed = compare_png(&ext_before, &ext_warm);
        assert!(
            ext_changed.pct_gt2 > 2.0,
            "[10_ext_keyframe] warm render did not reflect the keyed controls! diff={ext_changed:?}"
        );
        // Save into a temp dir (different dir from the scene) to also verify
        // BLO_WRITE_PATH_REMAP_RELATIVE keeps relative external textures intact.
        let ext_cold = h.render_cold_copy(&tmp_save_dir, "10_ext_keyframe", frame, 480, 270);
        let ext_vs_cold = compare_png(&ext_warm, &ext_cold);
        eprintln!(
            "PERSIST_MATRIX {:24} | vs_before: >2={:6.2}% mean={:6.2} | warm_vs_cold: max={:3}/255 mean={:.4} >2={:.3}%",
            "10a_ext_batch_const",
            ext_changed.pct_gt2,
            ext_changed.mean_channel,
            ext_vs_cold.max_channel,
            ext_vs_cold.mean_channel,
            ext_vs_cold.pct_gt2
        );
        assert!(
            ext_vs_cold.max_channel <= 16
                && ext_vs_cold.mean_channel < 0.05
                && ext_vs_cold.pct_gt2 < 0.25,
            "[10a_ext_batch_const] warm render diverged from cold render! diff={ext_vs_cold:?}"
        );

        // 10b. A binding write followed by keys on the same property.
        if let Some(prop) = &ext.py_prop {
            h.ok(
                "script.run",
                json!({"code": format!(
                    "D.objects.get({:?})[{:?}] = 25.0; return true;",
                    ext.control, prop
                )}),
            );
            h.ok(
                "script.run",
                key_two_interp(
                    &ext.control,
                    &format!("[\"{prop}\"]"),
                    0,
                    [(frame as f64 - 1.0, 25.0), (frame as f64 + 1.0, 25.0)],
                    "CONSTANT",
                ),
            );
            let ext_after_py = h.render_to("10b_ext_after_py", frame, 480, 270);
            let py_changed = compare_png(&ext_warm, &ext_after_py);
            assert!(
                py_changed.pct_gt2 > 5.0,
                "[10b_ext_py_then_kf] warm render did not reflect {prop}=25! diff={py_changed:?}"
            );
            let ext_py_cold =
                h.render_cold_copy(&tmp_save_dir, "10b_ext_py_then_kf", frame, 480, 270);
            let py_vs_cold = compare_png(&ext_after_py, &ext_py_cold);
            eprintln!(
                "PERSIST_MATRIX {:24} | vs_before: >2={:6.2}% mean={:6.2} | warm_vs_cold: max={:3}/255 mean={:.4} >2={:.3}%",
                "10b_ext_py_then_kf",
                py_changed.pct_gt2,
                py_changed.mean_channel,
                py_vs_cold.max_channel,
                py_vs_cold.mean_channel,
                py_vs_cold.pct_gt2
            );
            assert!(
                py_vs_cold.max_channel <= 16
                    && py_vs_cold.mean_channel < 0.05
                    && py_vs_cold.pct_gt2 < 0.25,
                "[10b_ext_py_then_kf] warm render diverged from cold render! diff={py_vs_cold:?}"
            );
        }

        // 11. Determinism across parallel GPU material prep (frame 1 -> frame 3 -> frame 1 -> frame 3).
        let _f1a = h.render_to("11_det_f1a", 1, 320, 180);
        let f3a = h.render_to("11_det_f3a", 3, 320, 180);
        let _f1b = h.render_to("11_det_f1b", 1, 320, 180);
        let f3b = h.render_to("11_det_f3b", 3, 320, 180);
        let det_diff = compare_png(&f3a, &f3b);
        eprintln!(
            "PERSIST_MATRIX {:24} | f3a_vs_f3b: max={:3}/255 mean={:.4} >2={:.3}%",
            "11_parallel_mat_det", det_diff.max_channel, det_diff.mean_channel, det_diff.pct_gt2
        );
        assert_eq!(
            det_diff.max_channel, 0,
            "parallel GPU material prep must be bit-for-bit deterministic! diff={det_diff:?}"
        );
    }
}
