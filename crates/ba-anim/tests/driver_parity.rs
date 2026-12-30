//! Blender 5.3.1 driver expression, variable, RNA path, `use_self`, and
//! F-Curve modifier parity tests, plus a 1,000-driver throughput benchmark.

use ba_anim::driver::{CompileError, CompiledExpr, Drivers};
use ba_blend::noise::{Basis, signed};
use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

const EXPR_ORACLE: &[(&str, f64)] = &[
    ("x + y * z - 0.5", -3.9000000953674316),
    ("7 // 2", 3.0),
    ("-7 // 2", -4.0),
    ("7 // -2", -4.0),
    ("-7 // -2", 3.0),
    ("7 % 3", 1.0),
    ("-7 % 3", 2.0),
    ("7 % -3", -2.0),
    ("3.5 % 1.5", 0.4999999403953552),
    ("-2 ** 2", -4.0),
    ("(-2) ** 2", 4.0),
    ("2 ** -3", 0.125),
    ("2 ** 3 ** 2", 512.0),
    ("x ** 2 + y ** 2", 1.684999942779541),
    ("~5", -6.0),
    ("~(-3)", 2.0),
    ("(0b1101 & 0b1011) | (0x04 ^ 0x01)", 13.0),
    ("1 << 3", 8.0),
    ("16 >> 2", 4.0),
    ("0x10 + 0o10 + 0b10", 26.0),
    ("1.0 if 0 <= x < 1 else 0.0", 1.0),
    ("1.0 if -2 < y <= -1.25 < x < z else 0.0", 1.0),
    ("1.0 if 0 > 1 > 1/0 else 4.5", 4.5),
    ("1.0 if w in (1, 2, 3) else 0.0", 1.0),
    ("1.0 if w not in [1, 3, 5] else 0.0", 1.0),
    ("1.0 if z in [1, 2] else 7.0", 7.0),
    ("(x and z) + (0 or y)", 1.75),
    ("not 0 and 5.0", 5.0),
    (
        "x * 2 if x > 0.5 else (x + 1 if x > 0.2 else -1)",
        1.350000023841858,
    ),
    ("(10, 20, 30, 40)[2]", 30.0),
    ("[10, 20, 30, 40][-1]", 40.0),
    ("sum([1, 2, 3, 4, 5][1:4])", 9.0),
    ("sum((1, 2, 3, 4, 5)[::2], 10)", 19.0),
    ("sum([1, 2, 3, 4][::-1][:2])", 7.0),
    ("len((x, y, z, w))", 4.0),
    ("min([z, x, y, w])", -1.25),
    ("max((z, x, y, w))", 3.0),
    ("pi + e + tau", 12.143059730529785),
    ("abs(y) + fabs(y)", 2.5),
    ("round(3.14159, 3)", 3.1419999599456787),
    ("round(2.675, 1)", 2.700000047683716),
    ("int(-3.9) + float(2) + bool(x) + bool(0)", 0.0),
    ("pow(2.5, 1.5)", 3.9528470039367676),
    ("clamp(x)", 0.3499999940395355),
    ("clamp(1.7)", 1.0),
    ("clamp(-0.4, 0.1, 0.9)", 0.10000000149011612),
    ("clamp(y, -0.5, 0.5)", -0.5),
    ("lerp(-2.0, 6.0, x)", 0.7999999523162842),
    ("smoothstep(0.1, 0.8, x)", 0.29154515266418457),
    ("radians(45.0) + degrees(pi / 6.0)", 30.785398483276367),
    ("sin(x) + cos(y) + tan(0.4)", 1.0810134410858154),
    (
        "asin(0.35) + acos(0.35) + atan(0.5) + atan2(1.0, -1.0)",
        4.39063835144043,
    ),
    ("sinh(0.5) + cosh(0.5) + tanh(0.75)", 2.283870220184326),
    (
        "sqrt(z) + exp(x) + log(z) + log(8.0, 2.0) + log2(16.0) + log10(1000.0)",
        14.249731063842773,
    ),
    (
        "floor(y) + ceil(y) + trunc(y) + fmod(-5.5, 2.0) + copysign(3.0, y)",
        -8.5,
    ),
    ("isfinite(x) + isinf(inf) + isnan(nan) + isfinite(inf)", 3.0),
    ("hypot(3.0, 4.0) + hypot(1.0, 2.0, 2.0)", 8.0),
    ("1 - clamp(x * 2.0, 0, 1)", 0.29999998211860657),
    (
        "max(0, min(1, (x - 0.1) / 0.6)) * (1 - max(0, y))",
        0.4166666567325592,
    ),
    ("sin(frame * 0.25) * 0.5 + 0.5", 0.5705599784851074),
    (
        "clamp(0.5 * (1.0 - cos(pi * x)), 0.0, 1.0)",
        0.2730047404766083,
    ),
    ("(1.0 / (1.0 + exp(-4.0 * (x - 0.5))))", 0.3543436825275421),
    (
        "smoothstep(0.0, 1.0, abs(y) - 0.5) * copysign(1.0, y)",
        -0.84375,
    ),
];

/// Noise expressions, stored in the file after those of [`EXPR_ORACLE`], with
/// their values built up from single samples of the lattice noise.
fn noise_expressions() -> Vec<(&'static str, f64)> {
    let layers = |p: [f32; 3], basis, scale: f32, gain: f64, weights: &[f64], hard: bool| {
        let (mut p, mut amplitude, mut sum) = (p, 1.0, 0.0);
        for weight in weights {
            let v = f64::from(signed(p, basis));
            sum += weight * amplitude * if hard { v.abs() } else { v };
            amplitude *= gain;
            p = p.map(|c| c * scale);
        }
        sum
    };
    let at = |basis| f64::from(signed([1.25, -0.5, 2.75], basis));
    let turbulent = [0.3, 1.7, -2.1];
    let fractal = [0.8, -1.2, 0.4];
    vec![
        ("noise.noise((1.25, -0.5, 2.75))", at(Basis::Classic)),
        (
            "noise.noise((1.25, -0.5, 2.75), noise_basis=\"PERLIN_NEW\")",
            at(Basis::Improved),
        ),
        (
            "noise.noise((1.25, -0.5, 2.75), noise_basis=\"BLENDER\")",
            at(Basis::Bold),
        ),
        (
            "noise.noise((1.25, -0.5, 2.75), noise_basis=\"CELLNOISE\")",
            at(Basis::Cell),
        ),
        (
            "noise.turbulence((0.3, 1.7, -2.1), 3, False)",
            layers(turbulent, Basis::Classic, 2.0, 0.5, &[1.0; 3], false),
        ),
        (
            "noise.turbulence((0.3, 1.7, -2.1), 4, True, noise_basis=\"PERLIN_NEW\", amplitude_scale=0.6, frequency_scale=2.1)",
            layers(turbulent, Basis::Improved, 2.1, 0.6, &[1.0; 4], true),
        ),
        (
            "noise.fractal((0.8, -1.2, 0.4), 0.75, 2.0, 3.5)",
            layers(
                fractal,
                Basis::Classic,
                2.0,
                2f64.powf(-0.75),
                &[1.0, 1.0, 1.0, 0.5],
                false,
            ),
        ),
        (
            "noise.fractal((0.8, -1.2, 0.4), 1.0, 2.0, 3.0, noise_basis=\"PERLIN_NEW\")",
            layers(fractal, Basis::Improved, 2.0, 0.5, &[1.0; 3], false),
        ),
    ]
}

fn expressions() -> Vec<(&'static str, f64)> {
    [EXPR_ORACLE, &noise_expressions()].concat()
}

const VAR_ORACLE: &[(&str, f64)] = &[
    ("loc_diff_ob", 5.0),
    ("rot_diff_ob", 1.4562931060791016),
    ("rot_diff_bone", 1.1487934589385986),
    ("tr_loc_x", 1.0),
    ("tr_scale_avg", 2.0),
    ("tr_scale_y", 3.999999761581421),
    ("tr_rot_x_auto", 0.40000003576278687),
    ("tr_rot_y_zyx", -0.018239960074424744),
    ("tr_quat_w", 0.817545473575592),
    ("tr_quat_x", 0.2968801259994507),
    ("tr_st_y_twist", -0.14749908447265625),
    ("tr_st_y_swing_x", 0.8065789341926575),
    ("tr_st_y_swing_w", 1.1403427124023438),
    ("tr_st_x_twist", 0.6966580152511597),
    ("tr_st_z_twist", 1.0252472162246704),
    ("sp_bone_prop", 0.75),
    ("sp_bone_con", 0.6500000357627869),
    ("sp_shape_key", 0.625),
    ("sp_shape_key_via_ob", 0.625),
    ("sp_mod_levels", 2.0),
    ("sp_mod_rlevels", 3.0),
    ("sp_mod_thick", 0.125),
    ("sp_ob_con", 0.41999998688697815),
    ("sp_mat_rough", 0.3700000047683716),
    ("sp_cam_lens", 85.0),
    ("sp_cam_via_ob", 85.0),
    ("sp_light_energy", 250.0),
    ("sp_world_g", 0.20000000298023224),
    ("sp_scene_exp", 0.75),
    ("ctx_scene_fps", 30.0),
    ("ctx_vl_prop", 2.5),
    ("self_loc_x", 8.25),
    ("self_loc_sum", 1.0),
    ("fm_gen_poly", -0.5),
    ("fm_gen_fact", 12.5),
    ("fm_fngen_sin", 1.7580233812332153),
    ("fm_limits", 2.25),
    ("fm_stepped", 4.5),
    ("fm_envelope", 9.5),
    ("fm_cycles_rep", 6.0),
    ("fm_cycles_mir", 0.5),
    ("fm_noise", 4.521234035491943),
    ("bpy_fallback", 112.0),
];

#[test]
fn compiled_vm_matches_blender_5_3_expressions() {
    let names = vec![
        "frame".to_owned(),
        "x".to_owned(),
        "y".to_owned(),
        "z".to_owned(),
        "w".to_owned(),
    ];
    let vars = [0.35f64, -1.25, 3.0, 2.0];
    let mut max_err = 0.0f64;
    let mut failures = Vec::new();
    let expressions = expressions();
    for &(expr, expected) in &expressions {
        let compiled = CompiledExpr::compile(expr, &names)
            .unwrap_or_else(|e| panic!("failed to compile {expr:?}: {e}"));
        let got = f64::from(compiled.eval_f32(12.0, &vars, &[]));
        let err = (got - expected).abs();
        let tol = 1e-6 * expected.abs().max(1.0);
        if err > max_err {
            max_err = err;
        }
        if err > tol {
            failures.push(format!(
                "{expr:?}: got {got}, expected {expected}, err={err:.3e}"
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "expression parity failures ({}/{}):\n{}",
        failures.len(),
        expressions.len(),
        failures.join("\n")
    );
    eprintln!(
        "driver_vm: {}/{} expressions matched (max_err={max_err:.3e})",
        expressions.len(),
        expressions.len()
    );
}

#[test]
fn math_aliases_swizzles_random_and_python_fallback() {
    let names = vec!["frame".to_owned(), "x".to_owned()];
    let cases = [
        ("math.sin(math.pi / 6.0) + math.cos(0.0)", 1.5),
        ("math.sqrt(math.pow(3.0, 2.0) + 16.0)", 5.0),
        ("math.tau - 2.0 * math.pi", 0.0),
        (
            "math.log2(8.0) + math.log10(100.0) + math.floor(math.e)",
            7.0,
        ),
        (
            "math.copysign(2.0, -x) + math.isfinite(x) + math.isinf(math.inf) + math.isnan(math.nan)",
            1.0,
        ),
        ("(1.5, 2.5, 3.5).y + (10, 20, 30, 40).w", 42.5),
        ("0x0", 0.0),
        ("x**2", 4.0),
        ("min(1,)", 1.0),
        ("clamp(-0.5, 0.2)", 0.2),
        ("0 <= noise.random() < 1", 1.0),
    ];
    for (expr, expected) in cases {
        let c =
            CompiledExpr::compile(expr, &names).unwrap_or_else(|e| panic!("compile {expr:?}: {e}"));
        let got = c.eval(1.0, &[2.0]).unwrap();
        assert!(
            (got - expected).abs() < 1e-12,
            "{expr:?}: got {got}, expected {expected}"
        );
    }
    for py_expr in [
        "bpy.context.scene.frame_current",
        "import math",
        "__import__('os')",
        "1; 2",
        "lambda x: x",
    ] {
        assert!(
            matches!(
                CompiledExpr::compile(py_expr, &names),
                Err(CompileError::RequiresPython(_))
            ),
            "{py_expr:?} should report RequiresPython"
        );
    }
}

#[test]
fn blend_file_drivers_match_blender_5_3() {
    let bytes = include_bytes!("driver_parity.blend");
    let file = ba_blend::Blend::parse(bytes).expect("open driver_parity.blend");

    // 1. All 71 expression drivers stored in Probe
    let probe = file
        .ids("OB")
        .find(|o| o.id_name() == "Probe")
        .expect("Probe object");
    let probe_drivers = Drivers::read_at(probe, 12.0).expect("read Probe drivers");
    assert!(
        probe_drivers.warnings().is_empty(),
        "{:?}",
        probe_drivers.warnings()
    );
    let mut pvals = BTreeMap::new();
    probe_drivers
        .evaluate(12.0, &mut pvals)
        .expect("eval Probe drivers");
    let mut failures = Vec::new();
    let mut max_err = 0.0f64;
    let expressions = expressions();
    for (i, &(expr, expected)) in expressions.iter().enumerate() {
        let key = (format!("[\"p{i}\"]"), 0);
        let got = f64::from(*pvals.get(&key).unwrap_or_else(|| panic!("missing {key:?}")));
        let err = (got - expected).abs();
        let tol = 1e-6 * expected.abs().max(1.0);
        max_err = max_err.max(err);
        if err > tol {
            failures.push(format!(
                "Probe.p{i} ({expr:?}): got {got}, expected {expected}, err={err:.3e}"
            ));
        }
    }

    // 2. All 43 variable / RNA / use_self / F-Curve modifier / bpy-fallback drivers in VarHost
    let vh = file
        .ids("OB")
        .find(|o| o.id_name() == "VarHost")
        .expect("VarHost object");
    let vh_drivers = Drivers::read_at(vh, 12.0).expect("read VarHost drivers");
    assert_eq!(
        vh_drivers.warnings().len(),
        1,
        "expected exactly 1 warning for bpy_fallback, got: {:?}",
        vh_drivers.warnings()
    );
    let mut vvals = BTreeMap::new();
    vh_drivers
        .evaluate(12.0, &mut vvals)
        .expect("eval VarHost drivers");
    for &(name, expected) in VAR_ORACLE {
        let key = (format!("[\"{name}\"]"), 0);
        let got = f64::from(*vvals.get(&key).unwrap_or_else(|| panic!("missing {key:?}")));
        let err = (got - expected).abs();
        let tol = 1e-6 * expected.abs().max(1.0);
        max_err = max_err.max(err);
        if err > tol {
            failures.push(format!(
                "VarHost.{name}: got {got}, expected {expected}, err={err:.3e}"
            ));
        }
    }

    assert!(
        failures.is_empty(),
        "blend driver parity failures ({}):\n{}",
        failures.len(),
        failures.join("\n")
    );
    eprintln!(
        "blend_drivers: {}/{} matched (max_err={max_err:.3e})",
        expressions.len() + VAR_ORACLE.len(),
        expressions.len() + VAR_ORACLE.len()
    );
}

#[test]
fn bench_1000_compiled_rig_drivers_per_frame() {
    let names = vec![
        "frame".to_owned(),
        "a".to_owned(),
        "b".to_owned(),
        "c".to_owned(),
    ];
    let templates = [
        "clamp(a * 0.5 + b * 0.25, 0.0, 1.0)",
        "1.0 - a",
        "smoothstep(0.1, 0.9, a) * (1.0 - max(0.0, b))",
        "lerp(-0.5, 0.5, clamp(a))",
        "a * 2.0 if 0.0 <= a < 0.5 else 1.0 - (a - 0.5) * 0.5",
        "sin(frame * 0.1 + c) * 0.25 + 0.5",
        "max(0.0, min(1.0, (a - b) * 1.5))",
        "sqrt(a * a + b * b) * 0.5",
        "a ** 2 * (3.0 - 2.0 * a)",
        "abs(a) + copysign(0.1, b)",
    ];
    let compiled: Vec<CompiledExpr> = (0..1000)
        .map(|i| CompiledExpr::compile(templates[i % templates.len()], &names).unwrap())
        .collect();
    assert!(compiled.iter().all(CompiledExpr::is_scalar_only));
    let vars = [0.42f64, -0.18, 1.3];
    // Warm up.
    let mut acc = 0.0f32;
    for f in 0..50 {
        for expr in &compiled {
            acc += expr.eval_f32(f64::from(f), &vars, &[]);
        }
    }
    black_box(acc);

    let iters = 500u32;
    let start = Instant::now();
    for f in 0..iters {
        let frame = f64::from(f);
        for expr in &compiled {
            acc += expr.eval_f32(black_box(frame), black_box(&vars), &[]);
        }
    }
    let elapsed = start.elapsed();
    black_box(acc);
    let ms_per_frame = elapsed.as_secs_f64() * 1000.0 / f64::from(iters);
    eprintln!(
        "bench_1000_compiled_rig_drivers: {ms_per_frame:.4} ms/frame ({:.1} us/frame, debug={})",
        ms_per_frame * 1000.0,
        cfg!(debug_assertions)
    );
    if !cfg!(debug_assertions) {
        assert!(
            ms_per_frame < 0.1,
            "1,000 compiled rig drivers took {ms_per_frame:.4} ms/frame (target < 0.1 ms)"
        );
    }
}
