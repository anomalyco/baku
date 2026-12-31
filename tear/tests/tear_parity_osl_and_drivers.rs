//! Track 7 — Blender 5.3 Driver expressions, F-curve modifiers, and `ShaderNodeScript` (OSL) parity.
//!
//! Covers:
//! - Driver expressions: arithmetic, chained comparisons (`0 < x < 1`), Python ternaries,
//!   `clamp`, `lerp`, `smoothstep`, `math.*`, `noise.*`
//! - Driver variable types: `SINGLE_PROP`, `TRANSFORMS`, `ROTATION_DIFF`, `LOC_DIFF`, `CONTEXT_PROP`
//! - `use_self` (`DRIVER_FLAG_USE_SELF = 1 << 7`)
//! - Driver F-curve modifiers (`FMODIFIER_TYPE_GENERATOR`, `FMODIFIER_TYPE_LIMITS`)
//! - `ShaderNodeScript` OSL parsing, SVM lowering, internal `Text` and external `.osl` bindings.

#[path = "support/blend53.rs"]
mod blend53;

use ba_data_abi::blend::Blend;
use ba_core::dom::{Handle, Kind, NativeEngine};
use ba_data_abi::scene_graph::Scene;
use blend53::BlendPatch;
use serde_json::json;
use std::fs;
use std::path::Path;

fn eval_obj_x(engine: &mut NativeEngine, obj: Handle, frame: i32) -> f64 {
    engine.frame_set(frame).unwrap();
    let mw = engine.get_json(obj, "matrix_world").unwrap();
    // Column-major 4x4: translation X is index 12.
    mw.as_array().unwrap()[12].as_f64().unwrap()
}

fn eval_expr_with_x(expr: &str, x_val: f32) -> f64 {
    let mut engine = NativeEngine::new().unwrap();
    let src = engine.create_object("Src", None).unwrap();
    engine.set_vec(src, "location", &[x_val, 0.0, 0.0]).unwrap();
    let dst = engine.create_object("Dst", None).unwrap();
    let curves = engine.driver_add(dst, "location", 0).unwrap();
    let fc = curves[0];
    engine.driver_set_type_name(fc, "SCRIPTED").unwrap();
    let var = engine.driver_variable_add(fc, "x").unwrap();
    engine.driver_set_variable_type_name(var, "SINGLE_PROP").unwrap();
    engine
        .driver_set_target(var, 0, Some(src), "location[0]")
        .unwrap();
    engine.driver_set_expression(fc, expr).unwrap();
    engine.flush_deferred().unwrap();
    eval_obj_x(&mut engine, dst, 1)
}

#[test]
fn driver_arithmetic_ternary_clamp_lerp_smoothstep_and_chained_cmp() {
    let cases = [
        ("2.0 * x + 3.0", 4.0_f32, 11.0_f64),
        ("clamp(x, 0.0, 1.0)", 2.5, 1.0),
        ("clamp(x, 0.0, 1.0)", -0.5, 0.0),
        ("lerp(10.0, 20.0, x)", 0.25, 12.5),
        ("smoothstep(0.0, 2.0, x)", 1.0, 0.5),
        ("10.0 if x > 0.0 else -10.0", 0.5, 10.0),
        ("10.0 if x > 0.0 else -10.0", -0.5, -10.0),
        ("1.0 if 0.0 < x < 1.0 else 0.0", 0.5, 1.0),
        ("1.0 if 0.0 < x < 1.0 else 0.0", 1.5, 0.0),
    ];
    for (expr, x, expected) in cases {
        let got = eval_expr_with_x(expr, x);
        assert!(
            (got - expected).abs() < 1e-4,
            "driver expr {expr:?} at x={x}: expected {expected}, got {got}"
        );
    }
}

#[test]
#[ignore = "parity-target:osl-and-drivers"]
fn driver_math_and_noise_namespace_functions() {
    let got_sin = eval_expr_with_x("math.sin(x) + math.cos(0.0)", std::f32::consts::FRAC_PI_2);
    assert!(
        (got_sin - 2.0).abs() < 1e-4,
        "math.sin(pi/2) + math.cos(0) expected 2.0, got {got_sin}"
    );
    let got_noise = eval_expr_with_x("noise.noise((x, 0.5, 0.25))", 1.25);
    assert!(
        got_noise.is_finite() && got_noise.abs() <= 1.0 && got_noise != 0.0,
        "noise.noise expected finite non-zero in [-1, 1], got {got_noise}"
    );
}

#[test]
fn driver_variable_types_transforms_loc_diff_rotation_diff() {
    // LOC_DIFF between (0,0,0) and (3,4,0) == 5.0.
    let mut engine = NativeEngine::new().unwrap();
    let a = engine.create_object("A", None).unwrap();
    let b = engine.create_object("B", None).unwrap();
    engine.set_vec(b, "location", &[3.0, 4.0, 0.0]).unwrap();
    let dst = engine.create_object("Dst", None).unwrap();
    let fc = engine.driver_add(dst, "location", 0).unwrap()[0];
    engine.driver_set_type_name(fc, "SCRIPTED").unwrap();
    let v = engine.driver_variable_add(fc, "d").unwrap();
    engine.driver_set_variable_type_name(v, "LOC_DIFF").unwrap();
    engine.driver_set_target_id(v, 0, Some(a)).unwrap();
    engine.driver_set_target_id(v, 1, Some(b)).unwrap();
    engine.driver_set_expression(fc, "d").unwrap();
    engine.flush_deferred().unwrap();
    let got_d = eval_obj_x(&mut engine, dst, 1);
    assert!((got_d - 5.0).abs() < 1e-4, "LOC_DIFF expected 5.0, got {got_d}");

    // ROTATION_DIFF between 0 and pi/2 around Z == pi/2.
    let mut eng2 = NativeEngine::new().unwrap();
    let ra = eng2.create_object("RA", None).unwrap();
    let rb = eng2.create_object("RB", None).unwrap();
    eng2.set_vec(rb, "rotation_euler", &[0.0, 0.0, std::f32::consts::FRAC_PI_2])
        .unwrap();
    let rdst = eng2.create_object("RDst", None).unwrap();
    let rfc = eng2.driver_add(rdst, "location", 0).unwrap()[0];
    eng2.driver_set_type_name(rfc, "SCRIPTED").unwrap();
    let rv = eng2.driver_variable_add(rfc, "ang").unwrap();
    eng2.driver_set_variable_type_name(rv, "ROTATION_DIFF").unwrap();
    eng2.driver_set_target_id(rv, 0, Some(ra)).unwrap();
    eng2.driver_set_target_id(rv, 1, Some(rb)).unwrap();
    eng2.driver_set_expression(rfc, "ang").unwrap();
    eng2.flush_deferred().unwrap();
    let got_ang = eval_obj_x(&mut eng2, rdst, 1);
    assert!(
        (got_ang - std::f64::consts::FRAC_PI_2).abs() < 1e-4,
        "ROTATION_DIFF expected pi/2, got {got_ang}"
    );

    // TRANSFORMS LOC_Y of (1, 7.5, 2) == 7.5.
    let mut eng3 = NativeEngine::new().unwrap();
    let ta = eng3.create_object("TA", None).unwrap();
    eng3.set_vec(ta, "location", &[1.0, 7.5, 2.0]).unwrap();
    let tdst = eng3.create_object("TDst", None).unwrap();
    let tfc = eng3.driver_add(tdst, "location", 0).unwrap()[0];
    eng3.driver_set_type_name(tfc, "SCRIPTED").unwrap();
    let tv = eng3.driver_variable_add(tfc, "ty").unwrap();
    eng3.driver_set_variable_type_name(tv, "TRANSFORMS").unwrap();
    eng3.driver_set_target_id(tv, 0, Some(ta)).unwrap();
    eng3.driver_set_target_transform_type(tv, 0, "LOC_Y").unwrap();
    eng3.driver_set_expression(tfc, "ty").unwrap();
    eng3.flush_deferred().unwrap();
    let got_ty = eval_obj_x(&mut eng3, tdst, 1);
    assert!((got_ty - 7.5).abs() < 1e-4, "TRANSFORMS LOC_Y expected 7.5, got {got_ty}");
}

#[test]
fn driver_context_prop_active_scene_frame() {
    // CONTEXT_PROP reading active scene frame_current.
    let mut engine = NativeEngine::new().unwrap();
    let dst = engine.create_object("Dst", None).unwrap();
    let fc = engine.driver_add(dst, "location", 0).unwrap()[0];
    engine.driver_set_type_name(fc, "SCRIPTED").unwrap();
    let v = engine.driver_variable_add(fc, "f").unwrap();
    engine.driver_set_variable_type_name(v, "CONTEXT_PROP").unwrap();
    engine
        .driver_set_target_context_property(v, 0, "ACTIVE_SCENE")
        .unwrap();
    engine.driver_set_target_path(v, 0, "frame_current").unwrap();
    engine.driver_set_expression(fc, "f * 2.0").unwrap();
    engine.flush_deferred().unwrap();
    let got = eval_obj_x(&mut engine, dst, 9);
    assert!((got - 18.0).abs() < 1e-4, "CONTEXT_PROP frame_current*2 expected 18, got {got}");
}

#[test]
#[ignore = "parity-target:osl-and-drivers"]
fn driver_use_self_expression() {
    // use_self: self.location[1] * 3.0.
    let mut eng2 = NativeEngine::new().unwrap();
    let ob = eng2.create_object("SelfOb", None).unwrap();
    eng2.set_vec(ob, "location", &[0.0, 2.5, 0.0]).unwrap();
    let fc2 = eng2.driver_add(ob, "location", 0).unwrap()[0];
    eng2.driver_set_type_name(fc2, "SCRIPTED").unwrap();
    eng2.flush_deferred().unwrap();
    let mut patch = BlendPatch::from_bytes(eng2.exact_save());
    let drv_old = patch.get_u64(fc2.old(), 0, "FCurve", "driver");
    patch.set_i64(drv_old, 0, "ChannelDriver", "flag", 1 << 7); // DRIVER_FLAG_USE_SELF
    patch.set_str(drv_old, 0, "ChannelDriver", "expression", "self.location[1] * 3.0");
    let mut eng2 = NativeEngine::from_bytes(&patch.finish()).unwrap();
    let ob2 = eng2.find(Kind::Object, "SelfOb").unwrap();
    let got_self = eval_obj_x(&mut eng2, ob2, 1);
    assert!(
        (got_self - 7.5).abs() < 1e-4,
        "use_self expression expected 7.5, got {got_self}"
    );
}

#[test]
#[ignore = "parity-target:osl-and-drivers"]
fn driver_fcurve_modifier_limits_clamps_output() {
    let mut engine = NativeEngine::new().unwrap();
    let ob = engine.create_object("Lim", None).unwrap();
    let fc = engine.driver_add(ob, "location", 0).unwrap()[0];
    engine.driver_set_type_name(fc, "SCRIPTED").unwrap();
    engine.driver_set_expression(fc, "10.0").unwrap();
    engine.flush_deferred().unwrap();

    let mut patch = BlendPatch::from_bytes(engine.exact_save());
    let fm = patch.add_data_struct(ob.old(), "FModifier", 1);
    let lim = patch.add_data_struct(ob.old(), "FMod_Limits", 1);
    patch.set_i64(fm, 0, "FModifier", "type", 6); // FMODIFIER_TYPE_LIMITS
    patch.set_f32(fm, 0, "FModifier", "influence", 1.0);
    patch.set_u64(fm, 0, "FModifier", "data", lim);
    patch.set_i64(lim, 0, "FMod_Limits", "flag", (1 << 2) | (1 << 3)); // USE_MINY | USE_MAXY
    patch.set_f32(lim, 0, "FMod_Limits", "rect.ymin", -2.0);
    patch.set_f32(lim, 0, "FMod_Limits", "rect.ymax", 3.5);
    patch.set_u64(fc.old(), 0, "FCurve", "modifiers.first", fm);
    patch.set_u64(fc.old(), 0, "FCurve", "modifiers.last", fm);

    let mut eng = NativeEngine::from_bytes(&patch.finish()).unwrap();
    let ob2 = eng.find(Kind::Object, "Lim").unwrap();
    let got = eval_obj_x(&mut eng, ob2, 1);
    assert!(
        (got - 3.5).abs() < 1e-4,
        "FMod_Limits(ymax=3.5) must clamp driver 10.0 to 3.5, got {got}"
    );
}

#[test]
#[ignore = "parity-target:osl-and-drivers"]
fn osl_shader_node_script_internal_and_external_svm_lowering() {
    let osl_src = r#"
shader tint_scale(
    color InColor = color(0.2, 0.4, 0.8),
    float Gain = 2.0,
    output color OutColor = color(0.0)
) {
    OutColor = InColor * Gain;
}
"#;
    let tmp = tempfile::tempdir().unwrap();
    let ext_path = tmp.path().join("tint_scale.osl");
    fs::write(&ext_path, osl_src).unwrap();

    for (label, external) in [("internal", false), ("external", true)] {
        let mut engine = NativeEngine::new().unwrap();
        let mat = engine.create(Kind::Material, "OslMat").unwrap();
        engine.enable_nodes(mat).unwrap();
        let tree = engine.node_tree(mat).unwrap().unwrap();
        let bsdf = engine.find_node(tree, "Principled BSDF").unwrap();
        let base_col = engine.find_socket(bsdf, "Base Color").unwrap();

        let script = engine
            .create_node(tree, "ShaderNodeScript", "OslTint")
            .unwrap();
        let in_col = engine
            .create_input_socket(script, "NodeSocketColor", "InColor", "InColor")
            .unwrap();
        engine
            .set_json(in_col, "default_value", json!([0.2, 0.4, 0.8, 1.0]))
            .unwrap();
        let gain = engine
            .create_input_socket(script, "NodeSocketFloat", "Gain", "Gain")
            .unwrap();
        engine.set_socket_float(gain, 2.0).unwrap();
        let out_col = engine
            .create_output_socket(script, "NodeSocketColor", "OutColor", "OutColor")
            .unwrap();
        engine
            .create_link(tree, script, out_col, bsdf, base_col)
            .unwrap();
        let txt = (!external).then(|| engine.create_text("tint_scale.osl", osl_src).unwrap());
        engine.flush_deferred().unwrap();

        let mut patch = BlendPatch::from_bytes(engine.exact_save());
        let st = patch.add_data_struct(mat.old(), "NodeShaderScript", 1);
        if external {
            patch.set_i64(st, 0, "NodeShaderScript", "mode", 1); // NODE_SCRIPT_EXTERNAL
            patch.set_str(st, 0, "NodeShaderScript", "filepath", "//tint_scale.osl");
        } else {
            patch.set_i64(st, 0, "NodeShaderScript", "mode", 0); // NODE_SCRIPT_INTERNAL
            patch.set_u64(script.old(), 0, "bNode", "id", txt.unwrap().old());
        }
        patch.set_u64(script.old(), 0, "bNode", "storage", st);

        let bytes = patch.finish();
        let blend = Blend::parse(&bytes).unwrap();
        let m = blend.materials().find(|m| m.name == "OslMat").unwrap();
        let mut scene = Scene::default();
        let graph = ba_core::blend_bridge::material_graph(&blend, &m, &mut scene, Path::new(tmp.path()))
            .unwrap_or_else(|e| panic!("{label} OSL ShaderNodeScript failed to lower: {e:#}"));
        let (&bsdf_id, bsdf_node) = graph
            .nodes
            .iter()
            .find(|(_, n)| n.ty == "principled_bsdf")
            .expect("principled_bsdf present");
        let linked = graph
            .links
            .iter()
            .any(|l| l.dst == bsdf_id && l.inlet == "base_color");
        let folded_to_scaled = matches!(
            bsdf_node.params.get("base_color"),
            Some(ba_data_abi::scene_graph::shader::Value::F3(c))
                if (c[0] - 0.4).abs() < 1e-3 && (c[1] - 0.8).abs() < 1e-3 && (c[2] - 1.6).abs() < 1e-3
        );
        assert!(
            linked || folded_to_scaled,
            "{label} OSL ShaderNodeScript must lower into SVM link or exact folded color (0.4, 0.8, 1.6); \
             nodes={:?} links={:?}",
            graph.nodes,
            graph.links
        );
    }
}
