//! T09 deep (materials/nodes) — shader utility nodes (Math, VectorMath,
//! ColorRamp, MapRange, MixColor, Separate/Combine, Mix FLOAT/VECTOR)
//! evaluated as an exact linear floating-point oracle through tiny Cycles CPU
//! EXR renders (\`P-BB-09D-S03-1\` .. \`P-BB-09D-S03-6\`).

use crate::common::{arg_b, arg_f, arg_s, exr_rgb_mean, near, render_cycles_exr, run_blood};
use ba_tear_bb::{Sandbox, bb_property, require_cycles};
use tear_pbt::prelude::*;

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

fn render_script(
    sb: &Sandbox,
    session: &str,
    script: &str,
    rel: &str,
    args: &[(String, String)],
    prop: &str,
) -> [f64; 3] {
    let _ = run_blood(sb, session, script, true, args, prop);
    let (_result, info) = render_cycles_exr(sb, session, rel, 0, 8, 8, 1, prop);
    assert_eq!((info.width, info.height), (8, 8), "{prop}: EXR dimensions");
    exr_rgb_mean(&info)
}

fn near_rgb(prop: &str, what: &str, got: [f64; 3], want: [f64; 3], tol: f64) {
    for (label, (g, w)) in ["R", "G", "B"]
        .into_iter()
        .zip(got.into_iter().zip(want))
    {
        near(prop, &format!("{what}.{label}"), g, w, tol);
    }
}

fn math_args(cases: [(&str, f64, f64, bool); 3]) -> Vec<(String, String)> {
    let mut args = Vec::with_capacity(12);
    for (i, (op, a, b, clamp)) in cases.into_iter().enumerate() {
        let n = i + 1;
        args.push(arg_s(&format!("op{n}"), op));
        args.push(arg_f(&format!("a{n}"), a));
        args.push(arg_f(&format!("b{n}"), b));
        args.push(arg_b(&format!("c{n}"), clamp));
    }
    args
}

struct VecCase {
    op: &'static str,
    a: [f64; 3],
    b: [f64; 3],
    scale: f64,
    scalar: bool,
    want: [f64; 3],
}

fn vec_args(case: &VecCase) -> Vec<(String, String)> {
    vec![
        arg_s("op", case.op),
        arg_f("ax", case.a[0]),
        arg_f("ay", case.a[1]),
        arg_f("az", case.a[2]),
        arg_f("bx", case.b[0]),
        arg_f("by", case.b[1]),
        arg_f("bz", case.b[2]),
        arg_f("sc", case.scale),
    ]
}

#[derive(Clone, Copy)]
struct MapCase {
    v: f64,
    fmin: f64,
    fmax: f64,
    tmin: f64,
    tmax: f64,
    clamp: bool,
    interp: &'static str,
    want: f64,
}

fn map_args(cases: &[MapCase; 3]) -> Vec<(String, String)> {
    let mut args = Vec::with_capacity(21);
    for (i, case) in cases.iter().enumerate() {
        let n = i + 1;
        args.push(arg_f(&format!("v{n}"), case.v));
        args.push(arg_f(&format!("fmin{n}"), case.fmin));
        args.push(arg_f(&format!("fmax{n}"), case.fmax));
        args.push(arg_f(&format!("tmin{n}"), case.tmin));
        args.push(arg_f(&format!("tmax{n}"), case.tmax));
        args.push(arg_b(&format!("clamp{n}"), case.clamp));
        args.push(arg_s(&format!("interp{n}"), case.interp));
    }
    args
}

fn map_range_expected(
    v: f64,
    fmin: f64,
    fmax: f64,
    tmin: f64,
    tmax: f64,
    clamp: bool,
    interp: u32,
) -> f64 {
    let mut t = (v - fmin) / (fmax - fmin);
    if clamp {
        t = t.clamp(0.0, 1.0);
    }
    let s = match interp {
        0 => t,
        1 => t * t * (3.0 - 2.0 * t),
        _ => t * t * t * (t * (6.0 * t - 15.0) + 10.0),
    };
    tmin + (tmax - tmin) * s
}

struct MixCase {
    blend: &'static str,
    fac: f64,
    cf: bool,
    cr: bool,
    want: [f64; 3],
}

fn mix_args(case: &MixCase, a: [f64; 3], b: [f64; 3]) -> Vec<(String, String)> {
    vec![
        arg_s("blend", case.blend),
        arg_f("fac", case.fac),
        arg_b("cf", case.cf),
        arg_b("cr", case.cr),
        arg_f("ar", a[0]),
        arg_f("ag", a[1]),
        arg_f("ab", a[2]),
        arg_f("br", b[0]),
        arg_f("bg", b[1]),
        arg_f("bb", b[2]),
    ]
}

fn blend_channel(idx: u32, a: f64, b: f64, fac: f64) -> f64 {
    let full = match idx {
        0 => b,
        1 => a + b,
        2 => a * b,
        3 => a - b,
        4 => 1.0 - (1.0 - a) * (1.0 - b),
        _ => unreachable!("blend index {idx}"),
    };
    a + (full - a) * fac
}

// ---------------------------------------------------------------------------
// Constant Blood scripts
// ---------------------------------------------------------------------------

const SCRIPT_MATH3: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let op1 = baku.arg_str("op1", "ADD")
    let op2 = baku.arg_str("op2", "ADD")
    let op3 = baku.arg_str("op3", "ADD")
    let a1 = baku.arg_f32("a1", 0.0)
    let b1 = baku.arg_f32("b1", 0.0)
    let a2 = baku.arg_f32("a2", 0.0)
    let b2 = baku.arg_f32("b2", 0.0)
    let a3 = baku.arg_f32("a3", 0.0)
    let b3 = baku.arg_f32("b3", 0.0)
    let c1 = baku.arg_bool("c1", false)
    let c2 = baku.arg_bool("c2", false)
    let c3 = baku.arg_bool("c3", false)
    let _ = s.sky(0.0, 0.0, 0.0)?
    let g = s.graph("MathProbe")?
    let m1 = g.math(op1)?.float("value1", a1)?.float("value2", b1)?.flag("use_clamp", c1)?
    let m2 = g.math(op2)?.float("value1", a2)?.float("value2", b2)?.flag("use_clamp", c2)?
    let m3 = g.math(op3)?.float("value1", a3)?.float("value2", b3)?.flag("use_clamp", c3)?
    let c = g.node("combine_color")?.input("red", m1, "value")?.input("green", m2, "value")?.input("blue", m3, "value")?
    let e = g.emission([1.0, 1.0, 1.0], 1.0)?.input("color", c, "color")?
    let _ = g.surface(e, "emission")?
    let _ = s.plane("Screen", 8.0, 8.0)?.mat(g.mat)?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, 0.0, 2.0).look_at(0.0, 0.0, 0.0) })?
    s.frame(0u32)?
}
"#;

const SCRIPT_VEC_VECTOR: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let op = baku.arg_str("op", "ADD")
    let ax = baku.arg_f32("ax", 0.0)
    let ay = baku.arg_f32("ay", 0.0)
    let az = baku.arg_f32("az", 0.0)
    let bx = baku.arg_f32("bx", 0.0)
    let by = baku.arg_f32("by", 0.0)
    let bz = baku.arg_f32("bz", 0.0)
    let sc = baku.arg_f32("sc", 1.0)
    let _ = s.sky(0.0, 0.0, 0.0)?
    let g = s.graph("VecProbe")?
    let n = g.vector_math(op)?.vec("vector1", [ax, ay, az])?.vec("vector2", [bx, by, bz])?.float("scale", sc)?
    let e = g.emission([1.0, 1.0, 1.0], 1.0)?.input("color", n, "vector")?
    let _ = g.surface(e, "emission")?
    let _ = s.plane("Screen", 8.0, 8.0)?.mat(g.mat)?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, 0.0, 2.0).look_at(0.0, 0.0, 0.0) })?
    s.frame(0u32)?
}
"#;

const SCRIPT_VEC_SCALAR: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let op = baku.arg_str("op", "ADD")
    let ax = baku.arg_f32("ax", 0.0)
    let ay = baku.arg_f32("ay", 0.0)
    let az = baku.arg_f32("az", 0.0)
    let bx = baku.arg_f32("bx", 0.0)
    let by = baku.arg_f32("by", 0.0)
    let bz = baku.arg_f32("bz", 0.0)
    let sc = baku.arg_f32("sc", 1.0)
    let _ = s.sky(0.0, 0.0, 0.0)?
    let g = s.graph("VecProbe")?
    let n = g.vector_math(op)?.vec("vector1", [ax, ay, az])?.vec("vector2", [bx, by, bz])?.float("scale", sc)?
    let c = g.node("combine_color")?.input("red", n, "value")?.float("green", 0.0)?.float("blue", 0.0)?
    let e = g.emission([1.0, 1.0, 1.0], 1.0)?.input("color", c, "color")?
    let _ = g.surface(e, "emission")?
    let _ = s.plane("Screen", 8.0, 8.0)?.mat(g.mat)?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, 0.0, 2.0).look_at(0.0, 0.0, 0.0) })?
    s.frame(0u32)?
}
"#;

const SCRIPT_RAMP_COLOR: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let interp = baku.arg_str("interp", "LINEAR")
    let fac = baku.arg_f32("fac", 0.5)
    let _ = s.sky(0.0, 0.0, 0.0)?
    let g = s.graph("RampProbe")?
    let r = g.color_ramp([baku.RampStop { pos: 0.0, color: [1.0, 0.0, 0.0, 1.0] }, baku.RampStop { pos: 0.25, color: [0.0, 1.0, 0.0, 1.0] }, baku.RampStop { pos: 1.0, color: [0.0, 0.0, 1.0, 1.0] }])?.text("interpolation", interp)?.float("fac", fac)?
    let e = g.emission([1.0, 1.0, 1.0], 1.0)?.input("color", r, "color")?
    let _ = g.surface(e, "emission")?
    let _ = s.plane("Screen", 8.0, 8.0)?.mat(g.mat)?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, 0.0, 2.0).look_at(0.0, 0.0, 0.0) })?
    s.frame(0u32)?
}
"#;

const SCRIPT_RAMP_ALPHA: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let interp = baku.arg_str("interp", "LINEAR")
    let fac = baku.arg_f32("fac", 0.5)
    let _ = s.sky(0.0, 0.0, 0.0)?
    let g = s.graph("RampAlphaProbe")?
    let r = g.color_ramp([baku.RampStop { pos: 0.0, color: [1.0, 1.0, 1.0, 0.2] }, baku.RampStop { pos: 1.0, color: [1.0, 1.0, 1.0, 0.8] }])?.text("interpolation", interp)?.float("fac", fac)?
    let e = g.emission([1.0, 1.0, 1.0], 1.0)?.input("strength", r, "alpha")?
    let _ = g.surface(e, "emission")?
    let _ = s.plane("Screen", 8.0, 8.0)?.mat(g.mat)?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, 0.0, 2.0).look_at(0.0, 0.0, 0.0) })?
    s.frame(0u32)?
}
"#;

const SCRIPT_MAP_RANGE3: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let v1 = baku.arg_f32("v1", 0.0)
    let fmin1 = baku.arg_f32("fmin1", 0.0)
    let fmax1 = baku.arg_f32("fmax1", 1.0)
    let tmin1 = baku.arg_f32("tmin1", 0.0)
    let tmax1 = baku.arg_f32("tmax1", 1.0)
    let clamp1 = baku.arg_bool("clamp1", true)
    let interp1 = baku.arg_str("interp1", "LINEAR")
    let v2 = baku.arg_f32("v2", 0.0)
    let fmin2 = baku.arg_f32("fmin2", 0.0)
    let fmax2 = baku.arg_f32("fmax2", 1.0)
    let tmin2 = baku.arg_f32("tmin2", 0.0)
    let tmax2 = baku.arg_f32("tmax2", 1.0)
    let clamp2 = baku.arg_bool("clamp2", true)
    let interp2 = baku.arg_str("interp2", "LINEAR")
    let v3 = baku.arg_f32("v3", 0.0)
    let fmin3 = baku.arg_f32("fmin3", 0.0)
    let fmax3 = baku.arg_f32("fmax3", 1.0)
    let tmin3 = baku.arg_f32("tmin3", 0.0)
    let tmax3 = baku.arg_f32("tmax3", 1.0)
    let clamp3 = baku.arg_bool("clamp3", true)
    let interp3 = baku.arg_str("interp3", "LINEAR")
    let _ = s.sky(0.0, 0.0, 0.0)?
    let g = s.graph("MapProbe")?
    let m1 = g.map_range(fmin1, fmax1, tmin1, tmax1, clamp1)?.text("range_type", interp1)?.float("value", v1)?
    let m2 = g.map_range(fmin2, fmax2, tmin2, tmax2, clamp2)?.text("range_type", interp2)?.float("value", v2)?
    let m3 = g.map_range(fmin3, fmax3, tmin3, tmax3, clamp3)?.text("range_type", interp3)?.float("value", v3)?
    let c = g.node("combine_color")?.input("red", m1, "result")?.input("green", m2, "result")?.input("blue", m3, "result")?
    let e = g.emission([1.0, 1.0, 1.0], 1.0)?.input("color", c, "color")?
    let _ = g.surface(e, "emission")?
    let _ = s.plane("Screen", 8.0, 8.0)?.mat(g.mat)?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, 0.0, 2.0).look_at(0.0, 0.0, 0.0) })?
    s.frame(0u32)?
}
"#;

const SCRIPT_MIX_COLOR: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let blend = baku.arg_str("blend", "MIX")
    let fac = baku.arg_f32("fac", 0.5)
    let cf = baku.arg_bool("cf", true)
    let cr = baku.arg_bool("cr", false)
    let ar = baku.arg_f32("ar", 0.0)
    let ag = baku.arg_f32("ag", 0.0)
    let ab = baku.arg_f32("ab", 0.0)
    let br = baku.arg_f32("br", 1.0)
    let bg = baku.arg_f32("bg", 1.0)
    let bb = baku.arg_f32("bb", 1.0)
    let _ = s.sky(0.0, 0.0, 0.0)?
    let g = s.graph("MixProbe")?
    let m = g.mix_color(blend, fac)?.flag("clamp_factor", cf)?.flag("clamp_result", cr)?.vec("a", [ar, ag, ab])?.vec("b", [br, bg, bb])?
    let e = g.emission([1.0, 1.0, 1.0], 1.0)?.input("color", m, "result")?
    let _ = g.surface(e, "emission")?
    let _ = s.plane("Screen", 8.0, 8.0)?.mat(g.mat)?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, 0.0, 2.0).look_at(0.0, 0.0, 0.0) })?
    s.frame(0u32)?
}
"#;

const SCRIPT_XYZ_SEP: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let x = baku.arg_f32("x", 0.2)
    let y = baku.arg_f32("y", 0.4)
    let z = baku.arg_f32("z", 0.6)
    let _ = s.sky(0.0, 0.0, 0.0)?
    let g = s.graph("XyzProbe")?
    let cx = g.node("combine_xyz")?.float("x", x)?.float("y", y)?.float("z", z)?
    let sx = g.node("separate_xyz")?.input("vector", cx, "vector")?
    let c = g.node("combine_color")?.input("red", sx, "x")?.input("green", sx, "y")?.input("blue", sx, "z")?
    let e = g.emission([1.0, 1.0, 1.0], 1.0)?.input("color", c, "color")?
    let _ = g.surface(e, "emission")?
    let _ = s.plane("Screen", 8.0, 8.0)?.mat(g.mat)?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, 0.0, 2.0).look_at(0.0, 0.0, 0.0) })?
    s.frame(0u32)?
}
"#;

const SCRIPT_XYZ_DIRECT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let x = baku.arg_f32("x", 0.2)
    let y = baku.arg_f32("y", 0.4)
    let z = baku.arg_f32("z", 0.6)
    let _ = s.sky(0.0, 0.0, 0.0)?
    let g = s.graph("XyzDirectProbe")?
    let cx = g.node("combine_xyz")?.float("x", x)?.float("y", y)?.float("z", z)?
    let e = g.emission([1.0, 1.0, 1.0], 1.0)?.input("color", cx, "vector")?
    let _ = g.surface(e, "emission")?
    let _ = s.plane("Screen", 8.0, 8.0)?.mat(g.mat)?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, 0.0, 2.0).look_at(0.0, 0.0, 0.0) })?
    s.frame(0u32)?
}
"#;

const SCRIPT_COLOR_RGB: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let cr = baku.arg_f32("cr", 0.3)
    let cg = baku.arg_f32("cg", 0.5)
    let cb = baku.arg_f32("cb", 0.25)
    let _ = s.sky(0.0, 0.0, 0.0)?
    let g = s.graph("ColorRgbProbe")?
    let c0 = g.node("combine_color")?.float("red", cr)?.float("green", cg)?.float("blue", cb)?
    let sx = g.node("separate_color")?.text("mode", "RGB")?.input("color", c0, "color")?
    let c1 = g.node("combine_color")?.input("red", sx, "red")?.input("green", sx, "green")?.input("blue", sx, "blue")?
    let e = g.emission([1.0, 1.0, 1.0], 1.0)?.input("color", c1, "color")?
    let _ = g.surface(e, "emission")?
    let _ = s.plane("Screen", 8.0, 8.0)?.mat(g.mat)?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, 0.0, 2.0).look_at(0.0, 0.0, 0.0) })?
    s.frame(0u32)?
}
"#;

const SCRIPT_COLOR_HSV_SPLIT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let cr = baku.arg_f32("cr", 1.0)
    let cg = baku.arg_f32("cg", 0.0)
    let cb = baku.arg_f32("cb", 0.0)
    let _ = s.sky(0.0, 0.0, 0.0)?
    let g = s.graph("ColorHsvSplitProbe")?
    let c0 = g.node("combine_color")?.float("red", cr)?.float("green", cg)?.float("blue", cb)?
    let sx = g.node("separate_color")?.text("mode", "HSV")?.input("color", c0, "color")?
    let c1 = g.node("combine_color")?.input("red", sx, "red")?.input("green", sx, "green")?.input("blue", sx, "blue")?
    let e = g.emission([1.0, 1.0, 1.0], 1.0)?.input("color", c1, "color")?
    let _ = g.surface(e, "emission")?
    let _ = s.plane("Screen", 8.0, 8.0)?.mat(g.mat)?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, 0.0, 2.0).look_at(0.0, 0.0, 0.0) })?
    s.frame(0u32)?
}
"#;

const SCRIPT_HSV_COMBINE: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let cr = baku.arg_f32("cr", 0.333333)
    let cg = baku.arg_f32("cg", 1.0)
    let cb = baku.arg_f32("cb", 1.0)
    let _ = s.sky(0.0, 0.0, 0.0)?
    let g = s.graph("ColorHsvCombineProbe")?
    let c = g.node("combine_color")?.text("mode", "HSV")?.float("red", cr)?.float("green", cg)?.float("blue", cb)?
    let e = g.emission([1.0, 1.0, 1.0], 1.0)?.input("color", c, "color")?
    let _ = g.surface(e, "emission")?
    let _ = s.plane("Screen", 8.0, 8.0)?.mat(g.mat)?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, 0.0, 2.0).look_at(0.0, 0.0, 0.0) })?
    s.frame(0u32)?
}
"#;

const SCRIPT_MIX_FLOAT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let blend = baku.arg_str("blend", "MIX")
    let fac = baku.arg_f32("fac", 0.5)
    let fa = baku.arg_f32("fa", 0.0)
    let fb = baku.arg_f32("fb", 1.0)
    let _ = s.sky(0.0, 0.0, 0.0)?
    let g = s.graph("MixFloatProbe")?
    let m = g.node("mix_float")?.text("blend_type", blend)?.float("fac", fac)?.float("a", fa)?.float("b", fb)?
    let c = g.node("combine_color")?.input("red", m, "result")?.float("green", 0.0)?.float("blue", 0.0)?
    let e = g.emission([1.0, 1.0, 1.0], 1.0)?.input("color", c, "color")?
    let _ = g.surface(e, "emission")?
    let _ = s.plane("Screen", 8.0, 8.0)?.mat(g.mat)?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, 0.0, 2.0).look_at(0.0, 0.0, 0.0) })?
    s.frame(0u32)?
}
"#;

const SCRIPT_MIX_VECTOR: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let blend = baku.arg_str("blend", "MIX")
    let fac = baku.arg_f32("fac", 0.5)
    let ar = baku.arg_f32("ar", 0.0)
    let ag = baku.arg_f32("ag", 0.0)
    let ab = baku.arg_f32("ab", 0.0)
    let br = baku.arg_f32("br", 1.0)
    let bg = baku.arg_f32("bg", 1.0)
    let bb = baku.arg_f32("bb", 1.0)
    let _ = s.sky(0.0, 0.0, 0.0)?
    let g = s.graph("MixVectorProbe")?
    let m = g.node("mix_vector")?.text("blend_type", blend)?.float("fac", fac)?.vec("a", [ar, ag, ab])?.vec("b", [br, bg, bb])?
    let e = g.emission([1.0, 1.0, 1.0], 1.0)?.input("color", m, "result")?
    let _ = g.surface(e, "emission")?
    let _ = s.plane("Screen", 8.0, 8.0)?.mat(g.mat)?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, 0.0, 2.0).look_at(0.0, 0.0, 0.0) })?
    s.frame(0u32)?
}
"#;

// ---------------------------------------------------------------------------
// P-BB-09D-S03-1: exact Math and VectorMath operations
// ---------------------------------------------------------------------------

#[test]
fn t09d_s03_math_and_vector_exact() {
    let Some(_worker) = require_cycles("P-BB-09D-S03-1") else {
        return;
    };
    let prop = "P-BB-09D-S03-1";
    let sb = Sandbox::new("t09-s03-math").unwrap();
    let session = "s";
    let tol = 3e-3;

    let got = render_script(
        &sb,
        session,
        SCRIPT_MATH3,
        "math.exr",
        &math_args([
            ("ADD", 0.7, 0.6, false),
            ("SUBTRACT", 0.8, 0.3, false),
            ("MULTIPLY", 0.6, 0.7, false),
        ]),
        prop,
    );
    near_rgb(prop, "Math ADD/SUBTRACT/MULTIPLY", got, [1.3, 0.5, 0.42], tol);

    let got = render_script(
        &sb,
        session,
        SCRIPT_MATH3,
        "math.exr",
        &math_args([
            ("DIVIDE", 0.9, 0.2, false),
            ("POWER", 2.0, 3.0, false),
            ("MINIMUM", 0.25, 0.75, false),
        ]),
        prop,
    );
    near_rgb(prop, "Math DIVIDE/POWER/MINIMUM", got, [4.5, 8.0, 0.25], tol);

    let got = render_script(
        &sb,
        session,
        SCRIPT_MATH3,
        "math.exr",
        &math_args([
            ("MAXIMUM", 0.25, 0.75, false),
            ("MODULO", 5.5, 2.0, false),
            ("SINE", std::f64::consts::FRAC_PI_2, 0.0, false),
        ]),
        prop,
    );
    near_rgb(prop, "Math MAXIMUM/MODULO/SINE", got, [0.75, 1.5, 1.0], tol);

    let got = render_script(
        &sb,
        session,
        SCRIPT_MATH3,
        "math.exr",
        &math_args([
            ("COSINE", 0.0, 0.0, false),
            ("ABSOLUTE", -0.4, 0.0, false),
            ("LESS_THAN", 0.3, 0.7, false),
        ]),
        prop,
    );
    near_rgb(prop, "Math COSINE/ABSOLUTE/LESS_THAN", got, [1.0, 0.4, 1.0], tol);

    let got = render_script(
        &sb,
        session,
        SCRIPT_MATH3,
        "math.exr",
        &math_args([
            ("GREATER_THAN", 0.8, 0.2, false),
            ("ADD", 0.7, 0.6, true),
            ("SUBTRACT", 0.2, 0.5, true),
        ]),
        prop,
    );
    near_rgb(prop, "Math GT/clamp ON", got, [1.0, 1.0, 0.0], tol);

    let got = render_script(
        &sb,
        session,
        SCRIPT_MATH3,
        "math.exr",
        &math_args([
            ("MAXIMUM", 0.2, 0.8, false),
            ("LESS_THAN", 0.8, 0.2, false),
            ("GREATER_THAN", 0.2, 0.8, false),
        ]),
        prop,
    );
    near_rgb(prop, "Math false comparisons", got, [0.8, 0.0, 0.0], tol);

    let cases = [
        VecCase {
            op: "ADD",
            a: [0.2, 0.4, 0.6],
            b: [0.1, 0.3, 0.5],
            scale: 1.0,
            scalar: false,
            want: [0.3, 0.7, 1.1],
        },
        VecCase {
            op: "SUBTRACT",
            a: [0.8, 0.5, 0.4],
            b: [0.3, 0.1, 0.1],
            scale: 1.0,
            scalar: false,
            want: [0.5, 0.4, 0.3],
        },
        VecCase {
            op: "CROSS_PRODUCT",
            a: [1.0, 0.0, 0.0],
            b: [0.0, 1.0, 0.0],
            scale: 1.0,
            scalar: false,
            want: [0.0, 0.0, 1.0],
        },
        VecCase {
            op: "SCALE",
            a: [0.2, 0.4, 0.6],
            b: [0.0, 0.0, 0.0],
            scale: 2.5,
            scalar: false,
            want: [0.5, 1.0, 1.5],
        },
        VecCase {
            op: "NORMALIZE",
            a: [3.0, 4.0, 0.0],
            b: [0.0, 0.0, 0.0],
            scale: 1.0,
            scalar: false,
            want: [0.6, 0.8, 0.0],
        },
        VecCase {
            op: "DOT_PRODUCT",
            a: [0.2, 0.4, 0.6],
            b: [0.5, 0.25, 0.75],
            scale: 1.0,
            scalar: true,
            want: [0.65, 0.0, 0.0],
        },
        VecCase {
            op: "LENGTH",
            a: [0.3, 0.4, 0.0],
            b: [0.0, 0.0, 0.0],
            scale: 1.0,
            scalar: true,
            want: [0.5, 0.0, 0.0],
        },
        VecCase {
            op: "DISTANCE",
            a: [0.2, 0.4, 0.6],
            b: [0.2, 0.7, 0.6],
            scale: 1.0,
            scalar: true,
            want: [0.3, 0.0, 0.0],
        },
    ];
    for case in &cases {
        let script = if case.scalar {
            SCRIPT_VEC_SCALAR
        } else {
            SCRIPT_VEC_VECTOR
        };
        let got = render_script(&sb, session, script, "vec.exr", &vec_args(case), prop);
        near_rgb(
            prop,
            &format!("VectorMath {} scalar={}", case.op, case.scalar),
            got,
            case.want,
            tol,
        );
    }
}

// ---------------------------------------------------------------------------
// P-BB-09D-S03-2: Math operations property test
// ---------------------------------------------------------------------------

#[test]
fn t09d_s03_math_ops_pbt() {
    let Some(_worker) = require_cycles("P-BB-09D-S03-2") else {
        return;
    };
    let prop = "P-BB-09D-S03-2";
    let sb = Sandbox::new("t09-s03-mathpbt").unwrap();
    let session = "s";
    bb_property(
        prop,
        4,
        gens::tuple((
            gens::u32_range(0..=4),
            gens::f32_range(0.1..=2.0),
            gens::f32_range(0.1..=2.0),
        )),
        |_cx, (op_idx, a, b)| {
            let a64 = f64::from(a);
            let b64 = f64::from(b);
            let (op, want) = match op_idx {
                0 => ("ADD", a64 + b64),
                1 => ("MULTIPLY", a64 * b64),
                2 => ("DIVIDE", a64 / b64),
                3 => ("MINIMUM", a64.min(b64)),
                _ => ("MAXIMUM", a64.max(b64)),
            };
            let args = math_args([
                (op, a64, b64, false),
                ("ADD", 0.0, 0.0, false),
                ("ADD", 0.0, 0.0, false),
            ]);
            let got = render_script(&sb, session, SCRIPT_MATH3, "math_pbt.exr", &args, prop);
            let tol = 3e-3 * (1.0 + want.abs());
            near_rgb(
                prop,
                &format!("Math {op} a={a64} b={b64}"),
                got,
                [want, 0.0, 0.0],
                tol,
            );
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-09D-S03-3: ColorRamp stops, LINEAR/CONSTANT/EASE and alpha
// ---------------------------------------------------------------------------

#[test]
fn t09d_s03_color_ramp_interpolation() {
    let Some(_worker) = require_cycles("P-BB-09D-S03-3") else {
        return;
    };
    let prop = "P-BB-09D-S03-3";
    let sb = Sandbox::new("t09-s03-ramp").unwrap();
    let session = "s";
    let tol = 3e-3;
    let ramp_args = |interp: &str, fac: f64| vec![arg_s("interp", interp), arg_f("fac", fac)];

    let got = render_script(
        &sb,
        session,
        SCRIPT_RAMP_COLOR,
        "ramp.exr",
        &ramp_args("LINEAR", 0.125),
        prop,
    );
    near_rgb(prop, "Ramp LINEAR 0.125", got, [0.5, 0.5, 0.0], tol);

    let got = render_script(
        &sb,
        session,
        SCRIPT_RAMP_COLOR,
        "ramp.exr",
        &ramp_args("LINEAR", 0.25),
        prop,
    );
    near_rgb(prop, "Ramp LINEAR 0.25", got, [0.0, 1.0, 0.0], tol);

    let got = render_script(
        &sb,
        session,
        SCRIPT_RAMP_COLOR,
        "ramp.exr",
        &ramp_args("LINEAR", 0.625),
        prop,
    );
    near_rgb(prop, "Ramp LINEAR 0.625", got, [0.0, 0.5, 0.5], tol);

    let got = render_script(
        &sb,
        session,
        SCRIPT_RAMP_COLOR,
        "ramp.exr",
        &ramp_args("CONSTANT", 0.24),
        prop,
    );
    near_rgb(prop, "Ramp CONSTANT 0.24", got, [1.0, 0.0, 0.0], tol);

    let got = render_script(
        &sb,
        session,
        SCRIPT_RAMP_COLOR,
        "ramp.exr",
        &ramp_args("CONSTANT", 0.30),
        prop,
    );
    near_rgb(prop, "Ramp CONSTANT 0.30", got, [0.0, 1.0, 0.0], tol);

    let got = render_script(
        &sb,
        session,
        SCRIPT_RAMP_COLOR,
        "ramp.exr",
        &ramp_args("EASE", 0.0),
        prop,
    );
    near_rgb(prop, "Ramp EASE 0.0", got, [1.0, 0.0, 0.0], tol);

    let got = render_script(
        &sb,
        session,
        SCRIPT_RAMP_COLOR,
        "ramp.exr",
        &ramp_args("EASE", 1.0),
        prop,
    );
    near_rgb(prop, "Ramp EASE 1.0", got, [0.0, 0.0, 1.0], tol);

    let got = render_script(
        &sb,
        session,
        SCRIPT_RAMP_COLOR,
        "ramp.exr",
        &ramp_args("EASE", 0.0625),
        prop,
    );
    near(prop, "Ramp EASE 0.0625 B", got[2], 0.0, tol);
    near(prop, "Ramp EASE 0.0625 sum", got[0] + got[1], 1.0, 3e-3);
    assert!(
        got[0] >= -tol && got[1] >= -tol && got[0] <= 1.0 + tol && got[1] <= 1.0 + tol,
        "{prop}: EASE ramp channels out of range: {got:?}"
    );
    let linear_dev = (got[0] - 0.75).abs().max((got[1] - 0.25).abs());
    assert!(
        linear_dev >= 0.02,
        "{prop}: EASE at 0.0625 must differ from LINEAR (0.75,0.25), got {got:?}"
    );

    let got = render_script(
        &sb,
        session,
        SCRIPT_RAMP_COLOR,
        "ramp.exr",
        &ramp_args("EASE", 0.4),
        prop,
    );
    near(prop, "Ramp EASE 0.4 R", got[0], 0.0, tol);
    near(prop, "Ramp EASE 0.4 G+B", got[1] + got[2], 1.0, 3e-3);
    assert!(
        got[1] > 0.5 && got[2] > 0.01 && got[2] < 0.5,
        "{prop}: EASE at 0.4 must interpolate inside second segment, got {got:?}"
    );

    let got = render_script(
        &sb,
        session,
        SCRIPT_RAMP_ALPHA,
        "ramp_alpha.exr",
        &ramp_args("LINEAR", 0.5),
        prop,
    );
    near_rgb(prop, "Ramp alpha 0.5", got, [0.5, 0.5, 0.5], tol);
}

// ---------------------------------------------------------------------------
// P-BB-09D-S03-4: MapRange clamp, interpolation, inverted ranges
// ---------------------------------------------------------------------------

#[test]
fn t09d_s03_map_range_pbt() {
    let Some(_worker) = require_cycles("P-BB-09D-S03-4") else {
        return;
    };
    let prop = "P-BB-09D-S03-4";
    let sb = Sandbox::new("t09-s03-map").unwrap();
    let session = "s";

    let l = |v, fmin, fmax, tmin, tmax, clamp, want| MapCase {
        v,
        fmin,
        fmax,
        tmin,
        tmax,
        clamp,
        interp: "LINEAR",
        want,
    };
    let deterministic = [
        [
            l(0.25, 0.0, 1.0, 10.0, 20.0, true, 12.5),
            l(-0.5, 0.0, 1.0, 10.0, 20.0, true, 10.0),
            l(1.5, 0.0, 1.0, 10.0, 20.0, true, 20.0),
        ],
        [
            l(-0.5, 0.0, 1.0, 10.0, 20.0, false, 5.0),
            l(1.5, 0.0, 1.0, 10.0, 20.0, false, 25.0),
            l(0.25, 1.0, 0.0, 0.0, 10.0, true, 7.5),
        ],
        [
            MapCase {
                interp: "SMOOTHSTEP",
                ..l(0.25, 0.0, 1.0, 0.0, 10.0, true, 1.5625)
            },
            MapCase {
                interp: "SMOOTHSTEP",
                ..l(0.75, 0.0, 1.0, 0.0, 10.0, true, 8.4375)
            },
            MapCase {
                interp: "SMOOTHSTEP",
                ..l(-1.0, 0.0, 1.0, 0.0, 10.0, true, 0.0)
            },
        ],
        [
            MapCase {
                interp: "SMOOTHSTEP",
                ..l(2.0, 0.0, 1.0, 0.0, 10.0, true, 10.0)
            },
            MapCase {
                interp: "SMOOTHERSTEP",
                ..l(0.25, 0.0, 1.0, 0.0, 10.0, true, 1.03515625)
            },
            MapCase {
                interp: "SMOOTHERSTEP",
                ..l(0.75, 0.0, 1.0, 0.0, 10.0, true, 8.96484375)
            },
        ],
        [
            l(1.2, 1.0, 0.0, 0.0, 10.0, true, 0.0),
            l(-0.2, 1.0, 0.0, 0.0, 10.0, true, 10.0),
            l(0.25, 0.0, 1.0, 10.0, 0.0, true, 7.5),
        ],
    ];
    for (idx, triple) in deterministic.iter().enumerate() {
        let got = render_script(
            &sb,
            session,
            SCRIPT_MAP_RANGE3,
            "map.exr",
            &map_args(triple),
            prop,
        );
        let want = [triple[0].want, triple[1].want, triple[2].want];
        near_rgb(prop, &format!("MapRange deterministic case {idx}"), got, want, 4e-3);
    }

    bb_property(
        prop,
        4,
        gens::tuple((
            gens::u32_range(0..=2),
            gens::bool(),
            gens::f32_range(0.0..=1.0),
            gens::f32_range(0.5..=2.0),
            gens::f32_range(2.0..=5.0),
        )),
        |_cx, (interp_idx, clamp, t, tmin, tmax)| {
            let interp = ["LINEAR", "SMOOTHSTEP", "SMOOTHERSTEP"][interp_idx as usize];
            let t64 = f64::from(t);
            let tmin64 = f64::from(tmin);
            let tmax64 = f64::from(tmax);
            let want = map_range_expected(t64, 0.0, 1.0, tmin64, tmax64, clamp, interp_idx);
            let zero = MapCase {
                v: 0.0,
                fmin: 0.0,
                fmax: 1.0,
                tmin: 0.0,
                tmax: 1.0,
                clamp: true,
                interp: "LINEAR",
                want: 0.0,
            };
            let cases = [
                MapCase {
                    v: t64,
                    fmin: 0.0,
                    fmax: 1.0,
                    tmin: tmin64,
                    tmax: tmax64,
                    clamp,
                    interp,
                    want,
                },
                zero,
                zero,
            ];
            let got = render_script(
                &sb,
                session,
                SCRIPT_MAP_RANGE3,
                "map_pbt.exr",
                &map_args(&cases),
                prop,
            );
            let tol = 4e-3 * (1.0 + want.abs());
            near(
                prop,
                &format!("MapRange {interp} clamp={clamp} t={t64} tmin={tmin64} tmax={tmax64}"),
                got[0],
                want,
                tol,
            );
            near(prop, "MapRange zero G", got[1], 0.0, 2e-3);
            near(prop, "MapRange zero B", got[2], 0.0, 2e-3);
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-09D-S03-5: MixColor blend types, factor and clamps
// ---------------------------------------------------------------------------

#[test]
fn t09d_s03_mix_color_pbt() {
    let Some(_worker) = require_cycles("P-BB-09D-S03-5") else {
        return;
    };
    let prop = "P-BB-09D-S03-5";
    let sb = Sandbox::new("t09-s03-mix").unwrap();
    let session = "s";
    let a = [0.6, 0.4, 0.6];
    let b = [0.8, 0.2, 0.4];
    let deterministic = [
        MixCase {
            blend: "MIX",
            fac: 0.0,
            cf: true,
            cr: false,
            want: a,
        },
        MixCase {
            blend: "MIX",
            fac: 1.0,
            cf: true,
            cr: false,
            want: b,
        },
        MixCase {
            blend: "MIX",
            fac: 0.5,
            cf: true,
            cr: false,
            want: [0.7, 0.3, 0.5],
        },
        MixCase {
            blend: "ADD",
            fac: 0.5,
            cf: true,
            cr: false,
            want: [1.0, 0.5, 0.8],
        },
        MixCase {
            blend: "SUBTRACT",
            fac: 0.5,
            cf: true,
            cr: false,
            want: [0.2, 0.3, 0.4],
        },
        MixCase {
            blend: "MULTIPLY",
            fac: 0.5,
            cf: true,
            cr: false,
            want: [0.54, 0.24, 0.42],
        },
        MixCase {
            blend: "SCREEN",
            fac: 0.5,
            cf: true,
            cr: false,
            want: [0.76, 0.46, 0.68],
        },
        MixCase {
            blend: "MIX",
            fac: 1.5,
            cf: true,
            cr: false,
            want: b,
        },
        MixCase {
            blend: "MIX",
            fac: 1.5,
            cf: false,
            cr: false,
            want: [0.9, 0.1, 0.3],
        },
        MixCase {
            blend: "ADD",
            fac: 1.0,
            cf: true,
            cr: true,
            want: [1.0, 0.6, 1.0],
        },
        MixCase {
            blend: "ADD",
            fac: 1.0,
            cf: true,
            cr: false,
            want: [1.4, 0.6, 1.0],
        },
    ];
    for case in &deterministic {
        let got = render_script(
            &sb,
            session,
            SCRIPT_MIX_COLOR,
            "mix.exr",
            &mix_args(case, a, b),
            prop,
        );
        near_rgb(
            prop,
            &format!(
                "MixColor {} fac={} cf={} cr={}",
                case.blend, case.fac, case.cf, case.cr
            ),
            got,
            case.want,
            3e-3,
        );
    }

    bb_property(
        prop,
        4,
        gens::tuple((
            gens::u32_range(0..=4),
            gens::f32_range(0.0..=1.0),
            gens::bool(),
            gens::bool(),
        )),
        |_cx, (blend_idx, fac, cf, cr)| {
            let blend = ["MIX", "ADD", "MULTIPLY", "SUBTRACT", "SCREEN"][blend_idx as usize];
            let fac64 = f64::from(fac);
            let want: [f64; 3] = std::array::from_fn(|i| {
                let mut v = blend_channel(blend_idx, a[i], b[i], fac64);
                if cr {
                    v = v.clamp(0.0, 1.0);
                }
                v
            });
            let case = MixCase {
                blend,
                fac: fac64,
                cf,
                cr,
                want,
            };
            let got = render_script(
                &sb,
                session,
                SCRIPT_MIX_COLOR,
                "mix_pbt.exr",
                &mix_args(&case, a, b),
                prop,
            );
            near_rgb(
                prop,
                &format!("MixColor {blend} fac={fac64} cf={cf} cr={cr}"),
                got,
                want,
                4e-3,
            );
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-09D-S03-6: Separate/Combine XYZ & Color (RGB/HSV), Mix FLOAT/VECTOR
// ---------------------------------------------------------------------------

#[test]
fn t09d_s03_separate_combine_mix() {
    let Some(_worker) = require_cycles("P-BB-09D-S03-6") else {
        return;
    };
    let prop = "P-BB-09D-S03-6";
    let sb = Sandbox::new("t09-s03-sep").unwrap();
    let session = "s";
    let tol = 3e-3;

    let xyz = vec![arg_f("x", 0.2), arg_f("y", 0.4), arg_f("z", 0.6)];
    let got = render_script(&sb, session, SCRIPT_XYZ_SEP, "xyz.exr", &xyz, prop);
    near_rgb(prop, "Separate/Combine XYZ", got, [0.2, 0.4, 0.6], tol);
    let got = render_script(&sb, session, SCRIPT_XYZ_DIRECT, "xyz_direct.exr", &xyz, prop);
    near_rgb(prop, "CombineXYZ direct", got, [0.2, 0.4, 0.6], tol);

    let rgb = vec![arg_f("cr", 1.0 / 3.0), arg_f("cg", 0.5), arg_f("cb", 0.25)];
    let got = render_script(&sb, session, SCRIPT_COLOR_RGB, "rgb.exr", &rgb, prop);
    near_rgb(prop, "Separate/Combine RGB", got, [1.0 / 3.0, 0.5, 0.25], tol);

    let red = vec![arg_f("cr", 1.0), arg_f("cg", 0.0), arg_f("cb", 0.0)];
    let got = render_script(&sb, session, SCRIPT_COLOR_HSV_SPLIT, "hsv_red.exr", &red, prop);
    near_rgb(prop, "SeparateColor HSV red", got, [0.0, 1.0, 1.0], tol);
    let gray = vec![arg_f("cr", 0.5), arg_f("cg", 0.5), arg_f("cb", 0.5)];
    let got = render_script(&sb, session, SCRIPT_COLOR_HSV_SPLIT, "hsv_gray.exr", &gray, prop);
    near_rgb(prop, "SeparateColor HSV gray", got, [0.0, 0.0, 0.5], tol);

    let hsv = vec![arg_f("cr", 1.0 / 3.0), arg_f("cg", 1.0), arg_f("cb", 1.0)];
    let got = render_script(&sb, session, SCRIPT_HSV_COMBINE, "hsv_combine.exr", &hsv, prop);
    near_rgb(prop, "CombineColor HSV green", got, [0.0, 1.0, 0.0], tol);

    let mf = vec![
        arg_s("blend", "MIX"),
        arg_f("fac", 0.25),
        arg_f("fa", 1.0),
        arg_f("fb", 5.0),
    ];
    let got = render_script(&sb, session, SCRIPT_MIX_FLOAT, "mf_mix.exr", &mf, prop);
    near_rgb(prop, "Mix FLOAT MIX", got, [2.0, 0.0, 0.0], tol);
    let mf2 = vec![
        arg_s("blend", "MULTIPLY"),
        arg_f("fac", 0.5),
        arg_f("fa", 2.0),
        arg_f("fb", 4.0),
    ];
    let got = render_script(&sb, session, SCRIPT_MIX_FLOAT, "mf_mul.exr", &mf2, prop);
    // Blender ShaderNodeMix blend_type only applies to RGBA; FLOAT and VECTOR
    // always blend linearly: mix(2, 4, 0.5) = 3.
    near_rgb(prop, "Mix FLOAT blend_type ignored (linear)", got, [3.0, 0.0, 0.0], tol);

    let mv = vec![
        arg_s("blend", "MIX"),
        arg_f("fac", 0.5),
        arg_f("ar", 1.0),
        arg_f("ag", 2.0),
        arg_f("ab", 3.0),
        arg_f("br", 3.0),
        arg_f("bg", 4.0),
        arg_f("bb", 5.0),
    ];
    let got = render_script(&sb, session, SCRIPT_MIX_VECTOR, "mv_mix.exr", &mv, prop);
    near_rgb(prop, "Mix VECTOR MIX", got, [2.0, 3.0, 4.0], tol);
    let mv2 = vec![
        arg_s("blend", "ADD"),
        arg_f("fac", 0.5),
        arg_f("ar", 1.0),
        arg_f("ag", 2.0),
        arg_f("ab", 3.0),
        arg_f("br", 2.0),
        arg_f("bg", 4.0),
        arg_f("bb", 6.0),
    ];
    let got = render_script(&sb, session, SCRIPT_MIX_VECTOR, "mv_add.exr", &mv2, prop);
    // blend_type is ignored for VECTOR as well: linear mix([1,2,3], [2,4,6], 0.5).
    near_rgb(prop, "Mix VECTOR blend_type ignored (linear)", got, [1.5, 3.0, 4.5], tol);
}
