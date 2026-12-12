//! Standalone Psychoscript Freestyle custom style module tests (runs without stock Blender):
//! custom JS predicates, CustomChainingIterator, custom JS stroke shaders, and clean diagnostic
//! rejection of legacy `.py` text datablocks.

#![cfg(feature = "script")]

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use blender_sys::BlenderEngine;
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
    let eng = BlenderEngine::init_default(false).expect("ba_init failed");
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
            .dispatch(cmd, &params, &eng, &mut state, &mut cfg, &specs)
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
            &eng,
            &mut state,
            &mut cfg,
            &specs,
        )
        .expect_err("Python Freestyle style module must fail render.frame with a clear message");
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
}
