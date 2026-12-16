//! Adopted Blender 5.3.0 Freestyle test suite (CPU / GPU-free portion):
//!
//! 1. All 3 Freestyle render regression `.blend` files in `tests/files/render/render_layer/`
//!    (`freestyle.blend`, `freestyle_stroke_material.blend`, `freestyle_stroke_texture.blend`),
//!    compared against Blender's own `cycles_renders/*.png` reference images with Blender's exact
//!    `oiiotool --fail 0.016 --failpercent 1.0 --diff` threshold (`render_report.py:319-320`),
//!    AND verified pixel-for-pixel against live stock `~/opt/blender/blender -b`.
//! 2. Portable Blender Python tests touching Freestyle:
//!    `tests/python/bl_rna_defaults.py:114` (`FreestyleLineStyle` defaults match stock Blender) and
//!    `tests/python/bl_blendfile_versioning.py:445` (`invalid_struct_size_linestyle_modifier.blend`).


use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use blender_sys::{BlenderEngine, shared_engine};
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

fn stock_blender_bin() -> Option<PathBuf> {
    let p = std::env::var_os("BA_STOCK_BLENDER")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var("HOME").unwrap_or_default()).join("opt/blender/blender")
        });
    p.is_file().then_some(p)
}

/// Exact Blender `render_report.py:diff_output` check: runs `oiiotool ref out --fail <t> --failpercent <p> --diff`
/// when available, and always cross-checks dimensions + per-pixel max normalized channel error.
fn assert_matches_reference(
    label: &str,
    ref_png: &Path,
    out_png: &Path,
    oiiotool: Option<&Path>,
    fail_threshold: f64,
    fail_percent: f64,
) {
    assert!(
        ref_png.is_file(),
        "{label}: missing reference {}",
        ref_png.display()
    );
    assert!(
        out_png.is_file(),
        "{label}: missing render {}",
        out_png.display()
    );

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
            "{label}: oiiotool FAILED against stock reference {} (threshold={fail_threshold}, fail_percent={fail_percent}):\n{}\n{}",
            ref_png.display(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    } else {
        // Fallback matching oiiotool's normalized [0..1] per-channel threshold & failpercent.
        let a = image::open(ref_png).expect("open ref").to_rgba8();
        let b = image::open(out_png).expect("open out").to_rgba8();
        assert_eq!(
            a.dimensions(),
            b.dimensions(),
            "{label}: image dimensions differ"
        );
        let total = (a.width() as usize) * (a.height() as usize);
        let mut over = 0usize;
        let mut max_err = 0.0f64;
        for (pa, pb) in a.pixels().zip(b.pixels()) {
            let mut px_err = 0.0f64;
            for c in 0..4 {
                let d = ((pa[c] as f64) - (pb[c] as f64)).abs() / 255.0;
                if d > px_err {
                    px_err = d;
                }
            }
            if px_err > max_err {
                max_err = px_err;
            }
            if px_err > fail_threshold {
                over += 1;
            }
        }
        let pct = (over as f64) * 100.0 / (total as f64);
        assert!(
            pct <= fail_percent,
            "{label}: {over}/{total} px ({pct:.4}% > {fail_percent}%) exceed threshold {fail_threshold} (max_err={max_err:.5})"
        );
    }
}

#[test]
fn adopted_blender_freestyle_suite_cpu() {
    shared_engine(|eng| {
        // A lane that requires the stock corpus fails loudly instead of reporting a green skip.
        let require = std::env::var("BA_REQUIRE_STOCK_CORPUS").as_deref() == Ok("1");
        let Some(blender_src) = blender_src_dir() else {
            assert!(
                !require,
                "BA_REQUIRE_STOCK_CORPUS=1 but the stock Blender test corpus was not found (BLENDER_SRC_DIR or ~/src/blender/tests/files/render/render_layer)"
            );
            eprintln!("skipping: BLENDER_SRC_DIR / ~/src/blender tests not found");
            return;
        };
        let oiiotool = find_oiiotool(&blender_src);
        let render_layer_dir = blender_src.join("tests/files/render/render_layer");
        let invalid_dir = blender_src.join("tests/files/invalid_blendfiles");

        let handlers = HandlerRegistry::new();
        let specs = SpecRegistry::load_all();
        let mut state = SessionState::new("freestyle-stock-adoption-cpu");
        let mut cfg = BaConfig {
            gpu: ba_protocol::GpuMode::Off,
            cycles_device: "CPU".into(),
            ..BaConfig::default()
        };
        let mut dispatch = |cmd: &str, params: Value| -> Result<Value, ba_protocol::CommandError> {
            handlers.dispatch(cmd, &params, eng, &mut state, &mut cfg, &specs)
        };

        let tmp = std::env::temp_dir().join(format!("ba_frs_adopt_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).expect("mkdir");

        // --- 1. Adopt all 3 Blender render_layer Freestyle tests on Cycles CPU ---
        // Exact Blender thresholds from tests/python/modules/render_report.py:319-320
        // (cycles_render_tests.py has no override for render_layer).
        const CYCLES_FAIL_THRESHOLD: f64 = 0.016;
        const CYCLES_FAIL_PERCENT: f64 = 1.0;

        let mut executed = 0usize;
        for scene_name in FREESTYLE_SCENES {
            let blend = render_layer_dir.join(format!("{scene_name}.blend"));
            let ref_png = render_layer_dir
                .join("cycles_renders")
                .join(format!("{scene_name}.png"));
            let out_png = tmp.join(format!("baku_cycles_{scene_name}.png"));

            assert!(
                blend.is_file() && ref_png.is_file(),
                "{}: stock corpus file missing (blend={}, reference={}); BA_REQUIRE_STOCK_CORPUS={require}",
                scene_name,
                blend.is_file(),
                ref_png.is_file()
            );
            dispatch("session.open", json!({"path": blend.to_string_lossy()}))
                .unwrap_or_else(|e| panic!("open {scene_name}: {e:?}"));

            dispatch(
                "render.frame",
                json!({
                    "frame": 1,
                    "engine": "CYCLES",
                    "path": out_png.to_string_lossy(),
                }),
            )
            .unwrap_or_else(|e| panic!("render {scene_name}: {e:?}"));

            let strokes = ba_freestyle::last_stroke_count();
            assert!(
                strokes > 0,
                "{scene_name}: expected Freestyle strokes > 0, got {strokes}"
            );

            executed += 1;
            assert_matches_reference(
                &format!("cycles/{scene_name}"),
                &ref_png,
                &out_png,
                oiiotool.as_deref(),
                CYCLES_FAIL_THRESHOLD,
                CYCLES_FAIL_PERCENT,
            );

            // Live stock Blender 5.3.0 cross-check (bit-exact / 0-pixel diff on Cycles CPU)
            if let Some(stock) = stock_blender_bin() {
                let prefix = tmp.join(format!("stock_cycles_{scene_name}_"));
                let out = Command::new(&stock)
                    // A stock Blender loads its own libs: cargo test puts our no-Python libusd_ms
                    // on LD_LIBRARY_PATH, which must not shadow the binary's own.
                    .env_remove("LD_LIBRARY_PATH")
                    .args(["-b", "--factory-startup", "--enable-autoexec"])
                    .arg(&blend)
                    .args(["-E", "CYCLES", "-o"])
                    .arg(format!("{}#", prefix.display()))
                    .args(["-F", "PNG", "-f", "1", "--", "--cycles-device", "CPU"])
                    .output()
                    .expect("run stock blender");
                let stock_png = PathBuf::from(format!("{}1.png", prefix.display()));
                assert!(
                    stock_png.is_file(),
                    "{scene_name}: stock Blender wrote no frame:\n{}",
                    String::from_utf8_lossy(&out.stdout)
                );
                let a = image::open(&out_png)
                    .expect("open baku")
                    .to_rgba8()
                    .into_raw();
                let b = image::open(&stock_png)
                    .expect("open stock")
                    .to_rgba8()
                    .into_raw();
                assert_eq!(a.len(), b.len(), "{scene_name}: size differs from stock");
                let diff_px = a.chunks(4).zip(b.chunks(4)).filter(|(x, y)| x != y).count();
                assert_eq!(
                    diff_px, 0,
                    "{scene_name}: {diff_px} pixels differ from live stock Blender 5.3.0!"
                );
            }
        }

        // --- 2. Adopt tests/python/bl_rna_defaults.py:114 (FreestyleLineStyle defaults) ---
        dispatch("session.reset", json!({})).expect("reset");
        let rna_defaults = dispatch(
            "script.run",
            json!({
                "code": r#"
                const ls = D.linestyles.new("DefaultCheck");
                return {
                    color: Array.from(ls.color),
                    alpha: ls.alpha,
                    thickness: ls.thickness,
                    thickness_position: ls.thickness_position,
                    thickness_ratio: ls.thickness_ratio,
                    caps: ls.caps,
                    chaining: ls.chaining,
                    use_chaining: ls.use_chaining,
                    use_same_object: ls.use_same_object,
                    rounds: ls.rounds,
                    use_sorting: ls.use_sorting,
                    sort_key: ls.sort_key,
                    integration_type: ls.integration_type,
                    use_dashed_line: ls.use_dashed_line,
                    use_nodes: ls.use_nodes,
                    texture_spacing: ls.texture_spacing,
                };
            "#
            }),
        )
        .expect("read linestyle defaults");
        let res = &rna_defaults["result"];
        assert_eq!(res["alpha"].as_f64(), Some(1.0));
        assert_eq!(res["thickness"].as_f64(), Some(3.0));
        assert_eq!(res["thickness_position"], json!("CENTER"));
        assert_eq!(res["caps"], json!("BUTT"));
        assert_eq!(res["chaining"], json!("PLAIN"));
        assert_eq!(res["use_chaining"], json!(true));
        assert_eq!(res["use_same_object"], json!(true));
        assert_eq!(res["rounds"].as_u64(), Some(3));
        assert_eq!(res["use_sorting"], json!(false));
        assert_eq!(res["sort_key"], json!("DISTANCE_FROM_CAMERA"));
        assert_eq!(res["integration_type"], json!("MEAN"));
        assert_eq!(res["use_dashed_line"], json!(false));
        assert_eq!(res["texture_spacing"].as_f64(), Some(1.0));

        // --- 3. Adopt tests/python/bl_blendfile_versioning.py:445 (corrupt linestyle modifier) ---
        let corrupt_blend = invalid_dir.join("invalid_struct_size_linestyle_modifier.blend");
        if require {
            assert!(
                corrupt_blend.is_file(),
                "BA_REQUIRE_STOCK_CORPUS=1 but {} is missing",
                corrupt_blend.display()
            );
        }
        if corrupt_blend.is_file() {
            let err = dispatch(
                "session.open",
                json!({"path": corrupt_blend.to_string_lossy()}),
            )
            .expect_err("corrupt linestyle blend must fail cleanly");
            assert!(
                !err.message.is_empty(),
                "corrupt linestyle blend error must have message"
            );
        }

        assert_eq!(
            executed,
            FREESTYLE_SCENES.len(),
            "every stock Freestyle scene must execute, never 0/0 (BA_REQUIRE_STOCK_CORPUS={require})"
        );
        let _ = std::fs::remove_dir_all(&tmp);
    });
}

/// A camera, a monkey and a Freestyle SCRIPT-mode view layer, small enough for a cheap render.
fn m5_scene(
    handlers: &HandlerRegistry,
    eng: &BlenderEngine,
    state: &mut SessionState,
    cfg: &mut BaConfig,
    specs: &SpecRegistry,
) {
    handlers
        .dispatch(
            "session.reset",
            &json!({"width": 32, "height": 32, "samples": 1}),
            eng,
            state,
            cfg,
            specs,
        )
        .expect("reset");
    handlers
        .dispatch(
            "script.run",
            &json!({"code": r#"
const sc = C.scene;
sc.render.engine = 'CYCLES';
sc.cycles.samples = 1;
sc.cycles.use_denoising = false;
sc.cycles.seed = 0;
sc.render.dither_intensity = 0.0;
sc.render.use_freestyle = true;
const cam = D.objects.new('Cam', D.cameras.new('Cam'));
sc.collection.objects.link(cam);
cam.location = [4.5, -4.5, 3.0];
const d = Vector([0, 0, 0]).sub(cam.location);
const back = d.mul(-1 / d.length);
const right = Vector([0, 0, 1]).cross(back).normalized();
const up = back.cross(right);
cam.rotation_euler = Matrix([[right.x, up.x, back.x], [right.y, up.y, back.y], [right.z, up.z, back.z]]).to_euler('XYZ').toArray();
sc.camera = cam;
await bpy.ops.mesh.primitive_monkey_add();
C.view_layer.use_freestyle = true;
C.view_layer.freestyle_settings.mode = 'SCRIPT';
return true;
"#}),
            eng,
            state,
            cfg,
            specs,
        )
        .expect("scene");
}

/// Set the view layer's style modules, in order, from (name, source) pairs.
fn m5_modules(
    handlers: &HandlerRegistry,
    eng: &BlenderEngine,
    state: &mut SessionState,
    cfg: &mut BaConfig,
    specs: &SpecRegistry,
    modules: &[(&str, &str)],
) {
    let mut code = "const fs = C.view_layer.freestyle_settings;
fs.mode = 'SCRIPT';
while (fs.modules.length > 0) fs.modules.remove(fs.modules[0]);
"
    .to_string();
    for (index, (name, source)) in modules.iter().enumerate() {
        code.push_str(&format!(
            "const t{index} = D.texts.new({name:?});
t{index}.from_string({source:?});
const m{index} = fs.modules.new();
m{index}.script = t{index};
m{index}.use = true;
"
        ));
    }
    code.push_str("return fs.modules.length;");
    handlers
        .dispatch("script.run", &json!({"code": code}), eng, state, cfg, specs)
        .expect("set style modules");
}

/// M5: a failing Module 1 followed by a valid Module 2 on the same view layer still fails the
/// render, and the error names Module 1. A later valid module never clears the first failure.
#[test]
fn freestyle_first_module_error_survives_a_valid_second_module() {
    shared_engine(|eng| {
        let handlers = HandlerRegistry::new();
        let specs = SpecRegistry::load_all();
        let mut state = SessionState::new("freestyle-multi-module");
        let mut cfg = BaConfig {
            gpu: ba_protocol::GpuMode::Off,
            cycles_device: "CPU".into(),
            ..BaConfig::default()
        };
        let dir = std::env::temp_dir().join(format!("ba_frs_m5_multi_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        m5_scene(&handlers, eng, &mut state, &mut cfg, &specs);
        let valid = "import { Operators, TrueUP1D, ConstantThicknessShader } from 'freestyle';
Operators.select(TrueUP1D());
Operators.create(TrueUP1D(), [ConstantThicknessShader(2)]);";
        m5_modules(
            &handlers,
            eng,
            &mut state,
            &mut cfg,
            &specs,
            &[
                (
                    "ModuleOneFails",
                    "import { Operators } from 'freestyle';
throw new Error('module-one-boom');",
                ),
                ("ModuleTwoValid", valid),
            ],
        );
        let path = dir.join("multi.png");
        let error = handlers
            .dispatch(
                "render.frame",
                &json!({"frame": 1, "path": path.to_string_lossy()}),
                eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .expect_err("a failing first module must fail the render");
        let message = format!("{:?}", error);
        assert!(
            message.contains("ModuleOneFails") && message.contains("module-one-boom"),
            "the error must name Module 1: {message}"
        );
        assert!(
            ba_freestyle::last_script_error().is_some_and(|m| m.contains("ModuleOneFails")),
            "a valid second module must not clear the first error: {:?}",
            ba_freestyle::last_script_error()
        );
        assert!(ba_freestyle::render_error_count() >= 1);
        assert!(!path.exists(), "a failed render must not publish an image");

        // Without the failing module the same scene renders, so the failure was the module.
        m5_modules(
            &handlers,
            eng,
            &mut state,
            &mut cfg,
            &specs,
            &[("ModuleTwoValid", valid)],
        );
        handlers
            .dispatch(
                "render.frame",
                &json!({"frame": 1, "path": path.to_string_lossy()}),
                eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .expect("the valid module renders");
        assert!(ba_freestyle::last_stroke_count() > 0);
        assert!(path.is_file());
        let _ = std::fs::remove_dir_all(&dir);
    });
}

/// M5: render.contact_sheet renders tiles through the same style modules, so a failing module
/// fails the command before the sheet is published.
#[test]
fn freestyle_contact_sheet_fails_instead_of_publishing() {
    shared_engine(|eng| {
        let handlers = HandlerRegistry::new();
        let specs = SpecRegistry::load_all();
        let mut state = SessionState::new("freestyle-contact-sheet-error");
        let mut cfg = BaConfig {
            gpu: ba_protocol::GpuMode::Off,
            cycles_device: "CPU".into(),
            ..BaConfig::default()
        };
        let dir = std::env::temp_dir().join(format!("ba_frs_m5_sheet_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        m5_scene(&handlers, eng, &mut state, &mut cfg, &specs);
        m5_modules(
            &handlers,
            eng,
            &mut state,
            &mut cfg,
            &specs,
            &[(
                "SheetModuleFails",
                "import { Operators } from 'freestyle';
throw new Error('sheet-module-boom');",
            )],
        );
        let path = dir.join("sheet.png");
        let error = handlers
            .dispatch(
                "render.contact_sheet",
                &json!({"frames": [1], "cols": 1, "tile_width": 32, "tile_height": 32,
                        "label_position": "none", "path": path.to_string_lossy()}),
                eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .expect_err("a failing style module must fail render.contact_sheet");
        let message = format!("{:?}", error);
        assert!(
            message.contains("SheetModuleFails") && message.contains("sheet-module-boom"),
            "the sheet error must name the failing module: {message}"
        );
        assert!(
            !path.exists(),
            "a failed contact sheet must not publish an image"
        );

        // A legacy Python style module fails the tiled path too, before publishing.
        m5_modules(
            &handlers,
            eng,
            &mut state,
            &mut cfg,
            &specs,
            &[(
                "SheetModulePython.py",
                "from freestyle.types import Operators
Operators.select(True)
",
            )],
        );
        let error = handlers
            .dispatch(
                "render.contact_sheet",
                &json!({"frames": [1], "cols": 1, "tile_width": 32, "tile_height": 32,
                        "label_position": "none", "path": path.to_string_lossy()}),
                eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .expect_err("a Python style module must fail render.contact_sheet");
        let message = format!("{error:?}");
        assert!(
            message.contains("Python") && message.contains("Psychoscript"),
            "the sheet error must explain Python is not run: {message}"
        );
        assert!(!path.exists(), "a Python sheet must not publish an image");

        // The same sheet with a valid module is written, so the failure was the style.
        m5_modules(
            &handlers,
            eng,
            &mut state,
            &mut cfg,
            &specs,
            &[(
                "SheetModuleValid",
                "import { Operators, TrueUP1D, ConstantThicknessShader } from 'freestyle';
Operators.select(TrueUP1D());
Operators.create(TrueUP1D(), [ConstantThicknessShader(2)]);",
            )],
        );
        handlers
            .dispatch(
                "render.contact_sheet",
                &json!({"frames": [1], "cols": 1, "tile_width": 32, "tile_height": 32,
                        "label_position": "none", "path": path.to_string_lossy()}),
                eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .expect("a valid contact sheet renders");
        assert!(path.is_file(), "the valid sheet is published");
        let _ = std::fs::remove_dir_all(&dir);
    });
}

/// M5 trust boundary: a style module saved in a .blend is refused on an ordinary open, and runs
/// only after the caller explicitly opens the file with run_scripts: true.
#[test]
fn freestyle_file_style_needs_run_scripts_opt_in() {
    shared_engine(|eng| {
        let handlers = HandlerRegistry::new();
        let specs = SpecRegistry::load_all();
        let mut state = SessionState::new("freestyle-trust-boundary");
        let mut cfg = BaConfig {
            gpu: ba_protocol::GpuMode::Off,
            cycles_device: "CPU".into(),
            ..BaConfig::default()
        };
        let dir = std::env::temp_dir().join(format!("ba_frs_m5_trust_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        m5_scene(&handlers, eng, &mut state, &mut cfg, &specs);
        m5_modules(
            &handlers,
            eng,
            &mut state,
            &mut cfg,
            &specs,
            &[(
                "FileStyleModule",
                "import { Operators, TrueUP1D, ConstantThicknessShader } from 'freestyle';
Operators.select(TrueUP1D());
Operators.create(TrueUP1D(), [ConstantThicknessShader(2)]);",
            )],
        );
        let blend = dir.join("styled.blend");
        handlers
            .dispatch(
                "session.save",
                &json!({"path": blend.to_string_lossy()}),
                eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .expect("save the styled file");
        // The text block is not registered: the opt-in is for the whole file, not for a script
        // that would run here.
        handlers
            .dispatch(
                "script.run",
                &json!({"code": "for (const t of D.texts) t.use_module = false; return D.texts.length;"}),
                eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .expect("unmark texts");
        handlers
            .dispatch(
                "session.save",
                &json!({"path": blend.to_string_lossy()}),
                eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .expect("save again");

        // A plain open: the file's style is untrusted and the render must refuse it.
        let out = handlers
            .dispatch(
                "session.open",
                &json!({"path": blend.to_string_lossy()}),
                eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .expect("a plain open keeps the scene");
        assert!(out.get("scripts_ran").is_none(), "{out}");
        let path = dir.join("untrusted.png");
        let error = handlers
            .dispatch(
                "render.frame",
                &json!({"frame": 1, "path": path.to_string_lossy()}),
                eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .expect_err("an untrusted file style must be refused");
        let message = format!("{:?}", error);
        assert!(
            message.contains("FileStyleModule")
                && message.contains("refused")
                && message.contains("opted in"),
            "the refusal must name the module and the opt-in: {message}"
        );
        assert!(!path.exists(), "a refused style must not publish an image");

        // The explicit opt-in grants the file's styles.
        let out = handlers
            .dispatch(
                "session.open",
                &json!({"path": blend.to_string_lossy(), "run_scripts": true}),
                eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .expect("run_scripts opens the file");
        assert_eq!(out["scripts_ran"], json!([]), "{out}");
        handlers
            .dispatch(
                "render.frame",
                &json!({"frame": 1, "path": path.to_string_lossy()}),
                eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .expect("the opted-in file style renders");
        assert!(ba_freestyle::last_stroke_count() > 0);
        assert!(ba_freestyle::last_script_error().is_none());
        assert!(path.is_file(), "the opted-in render is published");
        let _ = std::fs::remove_dir_all(&dir);
    });
}
