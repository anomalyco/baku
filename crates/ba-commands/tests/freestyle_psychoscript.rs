//! Standalone Psychoscript Freestyle custom style module tests (runs without stock Blender):
//! custom JS predicates, CustomChainingIterator, custom JS stroke shaders, and clean diagnostic
//! rejection of legacy `.py` text datablocks.


use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use blender_sys::{BlenderEngine, shared_engine};
use serde_json::{Value, json};

const SCENE_JS: &str = r#"
const sc = C.scene;
sc.render.engine = 'CYCLES';
sc.cycles.samples = 4;
sc.cycles.use_denoising = false;
sc.cycles.seed = 0;
sc.cycles.use_animated_seed = false;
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
const mat = D.materials.new('MatA');
mat.diffuse_color = [0.8, 0.2, 0.1, 1.0];
C.active_object.data.materials.append(mat);
const key = D.lights.new('Key', 'POINT');
const keyOb = D.objects.new('Key', key);
sc.collection.objects.link(keyOb);
key.energy = 600.0;
keyOb.location = [3.0, -3.0, 4.0];
C.view_layer.use_freestyle = true;
return true;
"#;

#[test]
fn freestyle_psychoscript_custom_style_modules() {
    shared_engine(|eng| {
        let handlers = HandlerRegistry::new();
        let specs = SpecRegistry::load_all();
        let mut state = SessionState::new("freestyle-psychoscript-modules");
        let mut cfg = BaConfig {
            gpu: ba_protocol::GpuMode::Off,
            cycles_device: "CPU".into(),
            ..BaConfig::default()
        };
        let mut ok = |cmd: &str, params: Value| -> Value {
            handlers
                .dispatch(cmd, &params, eng, &mut state, &mut cfg, &specs)
                .unwrap_or_else(|e| panic!("{cmd} failed: {e:?}"))
        };
        let dir = std::env::temp_dir().join(format!("ba_frs_ps_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");

        ok("session.reset", json!({"width": 64, "height": 48}));
        ok("script.run", json!({"code": SCENE_JS}));

        // 1. Custom JS predicate + CustomChainingIterator + custom JS stroke shader
        ok(
            "script.run",
            json!({
                "code": r#"
                const fs = C.view_layer.freestyle_settings;
                fs.mode = 'SCRIPT';
                while (fs.modules.length > 0) fs.modules.remove(fs.modules[0]);
                const txt = D.texts.new('custom_full.js');
                txt.from_string(`
                    import {
                      Operators, Nature, QuantitativeInvisibilityUP1D, NotUP1D, TrueUP1D,
                      CustomChainingIterator, BezierCurveShader, ConstantThicknessShader,
                      pyMaterialColorShader
                    } from "freestyle";
                    Operators.select((edge) => edge.qi === 0 && (edge.nature & (Nature.SILHOUETTE | Nature.CREASE)) !== 0);
                    const cit = CustomChainingIterator({
                      stayInSelection: true,
                      stayInUnvisited: true,
                      traverse: (cur, adj) => adj.find((e) => e.id[0] !== cur.id[0]) || null,
                    });
                    Operators.bidirectional_chain(cit, NotUP1D(QuantitativeInvisibilityUP1D(0)));
                    Operators.create(TrueUP1D(), [
                      BezierCurveShader(3),
                      ConstantThicknessShader(4),
                      pyMaterialColorShader(0.8),
                      (stroke) => {
                        for (let i = 0; i < stroke.length; i++) {
                          stroke.setAttr(i, { color: [0.9, 0.1, 0.2], alpha: 0.95 });
                        }
                      }
                    ]);
                `);
                const m = fs.modules.new();
                m.script = txt;
                m.use = true;
                return true;
            "#
            }),
        );
        let out1 = dir.join("custom_full.png");
        ok(
            "render.frame",
            json!({"frame": 1, "path": out1.to_string_lossy()}),
        );
        assert!(
            ba_freestyle::last_stroke_count() > 0,
            "Psychoscript custom style module produced 0 strokes (err={:?})",
            ba_freestyle::last_script_error()
        );
        assert!(ba_freestyle::last_script_error().is_none());

        // 2. Legacy Python `.py` text datablock fails cleanly with clear diagnostic (no crash)
        ok(
            "script.run",
            json!({
                "code": r#"
                const fs = C.view_layer.freestyle_settings;
                while (fs.modules.length > 0) fs.modules.remove(fs.modules[0]);
                const txt = D.texts.new('legacy.py');
                txt.from_string("from freestyle.types import Operators\nOperators.select(True)\n");
                const m = fs.modules.new();
                m.script = txt;
                m.use = true;
                return true;
            "#
            }),
        );
        let out2 = dir.join("legacy_rejected.png");
        let err = handlers
            .dispatch(
                "render.frame",
                &json!({"frame": 1, "path": out2.to_string_lossy()}),
                eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .expect_err(
                "Python Freestyle style module must fail render.frame with a clear message",
            );
        assert!(
            err.message.contains("Python") && err.message.contains("Psychoscript"),
            "unexpected render.frame error: {err:?}"
        );
        let err_msg = ba_freestyle::last_script_error()
            .expect("Python text style module must also record last_script_error");
        assert!(
            err_msg.contains("Python") && err_msg.contains("Psychoscript"),
            "unexpected diagnostic: {err_msg}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    });
}

fn set_style_module(
    handlers: &HandlerRegistry,
    eng: &BlenderEngine,
    state: &mut SessionState,
    cfg: &mut BaConfig,
    specs: &SpecRegistry,
    name: &str,
    source: &str,
) {
    let code = format!(
        "const fs = C.view_layer.freestyle_settings;
         fs.mode = 'SCRIPT';
         while (fs.modules.length > 0) fs.modules.remove(fs.modules[0]);
         const txt = D.texts.new({name:?});
         txt.from_string({source:?});
         const m = fs.modules.new();
         m.script = txt;
         m.use = true;
         return true;"
    );
    handlers
        .dispatch("script.run", &json!({"code": code}), eng, state, cfg, specs)
        .unwrap_or_else(|e| panic!("set style module {name}: {e:?}"));
}

fn render_still(
    handlers: &HandlerRegistry,
    eng: &BlenderEngine,
    state: &mut SessionState,
    cfg: &mut BaConfig,
    specs: &SpecRegistry,
    path: &std::path::Path,
) -> Result<Value, ba_protocol::CommandError> {
    handlers.dispatch(
        "render.frame",
        &json!({"frame": 1, "path": path.to_string_lossy()}),
        eng,
        state,
        cfg,
        specs,
    )
}

/// M2: the native Freestyle boundary rejects out-of-range view-map indices, forged or null
/// descriptors, re-entrant structural operators from inside a callback and invalid resample
/// arguments. Every case is a clean command error, never a crash, and a valid module still renders
/// afterwards.
#[test]
fn freestyle_native_boundary_rejects_invalid_input() {
    shared_engine(|eng| {
        let handlers = HandlerRegistry::new();
        let specs = SpecRegistry::load_all();
        let mut state = SessionState::new("freestyle-native-boundary");
        let mut cfg = BaConfig {
            gpu: ba_protocol::GpuMode::Off,
            cycles_device: "CPU".into(),
            ..BaConfig::default()
        };
        let mut ok = |cmd: &str, params: Value| -> Value {
            handlers
                .dispatch(cmd, &params, eng, &mut state, &mut cfg, &specs)
                .unwrap_or_else(|e| panic!("{cmd} failed: {e:?}"))
        };
        let dir = std::env::temp_dir().join(format!("ba_frs_boundary_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        ok("session.reset", json!({"width": 64, "height": 48}));
        ok("script.run", json!({"code": SCENE_JS}));
        ok(
            "script.run",
            json!({"code": "C.view_layer.freestyle_settings.mode = 'SCRIPT'; return true;"}),
        );

        let cases: [(&str, String, &str); 11] = [
            (
                "view_map_orientation_negative",
                "import { ContextFunctions } from 'freestyle';
ContextFunctions.read_directional_view_map_pixel(-1, 0, 0, 0);"
                    .into(),
                "orientation",
            ),
            (
                "view_map_orientation_high",
                "import { ContextFunctions } from 'freestyle';
ContextFunctions.read_directional_view_map_pixel(1048576, 0, 0, 0);"
                    .into(),
                "out of range",
            ),
            (
                "view_map_level_high",
                "import { ContextFunctions } from 'freestyle';
ContextFunctions.read_complete_view_map_pixel(30, 0, 0);"
                    .into(),
                "level",
            ),
            (
                "forged_unary_predicate",
                "import { Operators } from 'freestyle';
Operators.select({ __native_up1d: 99 });"
                    .into(),
                "UnaryPredicate1D",
            ),
            (
                "forged_shader",
                "import { Operators, TrueUP1D } from 'freestyle';
Operators.select(TrueUP1D());
Operators.create(TrueUP1D(), [{ __native_shader: 99 }]);"
                    .into(),
                "StrokeShader",
            ),
            (
                "null_shader",
                "import { Operators, TrueUP1D } from 'freestyle';
Operators.select(TrueUP1D());
Operators.create(TrueUP1D(), [null]);"
                    .into(),
                "TypeError",
            ),
            (
                "reentrant_reset",
                "import { Operators, TrueUP1D, QuantitativeInvisibilityUP1D } from 'freestyle';
Operators.select(QuantitativeInvisibilityUP1D(0));
Operators.create(TrueUP1D(), [(stroke) => { Operators.reset(); }]);"
                    .into(),
                "callback is active",
            ),
            (
                "reentrant_select",
                "import { Operators, TrueUP1D } from 'freestyle';
Operators.select(TrueUP1D());
Operators.create(TrueUP1D(), [(stroke) => { Operators.select(TrueUP1D()); }]);"
                    .into(),
                "callback is active",
            ),
            (
                "resample_negative",
                "import { Operators, TrueUP1D } from 'freestyle';
Operators.select(TrueUP1D());
Operators.create(TrueUP1D(), [(stroke) => { stroke.resample(-4); }]);"
                    .into(),
                "resample",
            ),
            (
                "resample_nonfinite",
                "import { Operators, TrueUP1D } from 'freestyle';
Operators.select(TrueUP1D());
Operators.create(TrueUP1D(), [(stroke) => { stroke.resample(NaN); }]);"
                    .into(),
                "resample",
            ),
            (
                "resample_excessive",
                "import { Operators, TrueUP1D } from 'freestyle';
Operators.select(TrueUP1D());
Operators.create(TrueUP1D(), [(stroke) => { stroke.resample(1000000000); }]);"
                    .into(),
                "resample",
            ),
        ];
        for (name, source, needle) in cases {
            set_style_module(&handlers, eng, &mut state, &mut cfg, &specs, name, &source);
            let error = render_still(
                &handlers,
                eng,
                &mut state,
                &mut cfg,
                &specs,
                &dir.join(format!("{name}.png")),
            )
            .expect_err(&format!("{name}: render.frame unexpectedly succeeded"));
            let message = format!("{:?}", error);
            assert!(
                message.contains(needle),
                "{name}: error must name {needle:?}: {message}"
            );
            assert_eq!(
                error.code,
                ba_protocol::ErrorCode::BlenderError,
                "{name}: {message}"
            );
            // The failed style module is the one reported; nothing was published.
            assert!(
                ba_freestyle::last_script_error().is_some_and(|message| message.contains(name)),
                "{name}: last_script_error must name the module: {:?}",
                ba_freestyle::last_script_error()
            );
            assert!(
                !dir.join(format!("{name}.png")).exists(),
                "{name}: a refused style must not publish an image"
            );
        }

        // Healthy afterwards: a valid module still produces strokes, with no recorded error.
        set_style_module(
            &handlers,
            eng,
            &mut state,
            &mut cfg,
            &specs,
            "valid_after_rejections",
            "import { Operators, TrueUP1D, ConstantThicknessShader } from 'freestyle';
Operators.select(TrueUP1D());
Operators.create(TrueUP1D(), [ConstantThicknessShader(2)]);",
        );
        let valid = dir.join("valid_after_rejections.png");
        render_still(&handlers, eng, &mut state, &mut cfg, &specs, &valid)
            .expect("a valid style module must render after the rejected ones");
        assert!(
            ba_freestyle::last_stroke_count() > 0,
            "valid module produced no strokes (err={:?})",
            ba_freestyle::last_script_error()
        );
        assert!(
            ba_freestyle::last_script_error().is_none(),
            "a valid module must not inherit a prior error: {:?}",
            ba_freestyle::last_script_error()
        );
        assert_eq!(ba_freestyle::render_error_count(), 0);
        assert!(valid.is_file(), "the valid render must be published");
        let _ = std::fs::remove_dir_all(&dir);
    });
}
