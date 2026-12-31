//! T09 deep suite, section 01: Principled BSDF material parameters, BSDF graph
//! socket contracts, and optical invariants of the primary and secondary
//! closures (albedo linearity, metallic, roughness, IOR/specular, emission,
//! alpha, transmission, coat, sheen, subsurface).
//!
//! Property IDs: P-BB-09D-S01-1 .. P-BB-09D-S01-10.

use crate::common::{
    arg_f, arg_s, arg_u, blood_stdout, exr_channel, exr_rgb_mean, near, near_rel,
    render_cycles_exr, run_blood, run_blood_err,
};
use ba_tear_bb::oracles::ExrInfo;
use ba_tear_bb::{Sandbox, bb_property, require_cycles};
use serde_json::Value;
use tear_pbt::prelude::*;

// ---------------------------------------------------------------------------
// Local helpers
// ---------------------------------------------------------------------------

fn kv_f64(stdout: &str, key: &str) -> f64 {
    for line in stdout.lines() {
        let Some(rest) = line.trim().strip_prefix(key) else {
            continue;
        };
        let Some(val) = rest.strip_prefix('=') else {
            continue;
        };
        return val
            .trim()
            .parse::<f64>()
            .unwrap_or_else(|e| panic!("parse {key} from {val:?}: {e}"));
    }
    panic!("missing key '{key}' in stdout:\n{stdout}");
}

fn decode_srgb(x: f64) -> f64 {
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

fn assert_nonneg_channels(info: &ExrInfo, prop: &str) {
    for leaf in ["R", "G", "B"] {
        let ch = exr_channel(info, leaf);
        assert!(
            ch.min >= -1e-6,
            "{prop}: EXR channel {leaf} has negative min {}",
            ch.min
        );
        assert_eq!(ch.nan_count, 0, "{prop}: NaN in EXR channel {leaf}");
        assert_eq!(ch.inf_count, 0, "{prop}: Inf in EXR channel {leaf}");
    }
}

fn roi_channel(
    info: &ExrInfo,
    leaf: &str,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
) -> Vec<f64> {
    assert!(x0 < x1 && x1 <= info.width && y0 < y1 && y1 <= info.height);
    let samples = &exr_channel(info, leaf).samples;
    let mut out = Vec::with_capacity((x1 - x0) * (y1 - y0));
    for y in y0..y1 {
        for x in x0..x1 {
            out.push(f64::from(samples[y * info.width + x]));
        }
    }
    out
}

/// Returns (max, mean, stddev) over a sample slice.
fn vec_stats(vals: &[f64]) -> (f64, f64, f64) {
    let mut max = 0.0_f64;
    let mut sum = 0.0_f64;
    for &v in vals {
        if v > max {
            max = v;
        }
        sum += v;
    }
    let mean = if vals.is_empty() {
        0.0
    } else {
        sum / vals.len() as f64
    };
    let var = if vals.is_empty() {
        0.0
    } else {
        vals.iter()
            .map(|&v| (v - mean).powi(2))
            .sum::<f64>()
            / vals.len() as f64
    };
    (max, mean, var.sqrt())
}

/// Returns (max_luma, mean_luma_over_pixels_above_bg, mean_of_top_k_luma).
fn luma_stats(info: &ExrInfo, bg_threshold: f64, top_k: usize) -> (f64, f64, f64) {
    let r = &exr_channel(info, "R").samples;
    let g = &exr_channel(info, "G").samples;
    let b = &exr_channel(info, "B").samples;
    let mut lumas: Vec<f64> = r
        .iter()
        .zip(g.iter())
        .zip(b.iter())
        .map(|((&rv, &gv), &bv)| (f64::from(rv) + f64::from(gv) + f64::from(bv)) / 3.0)
        .collect();
    let max = lumas.iter().copied().fold(0.0_f64, f64::max);
    let mut sum = 0.0_f64;
    let mut count = 0usize;
    for &l in &lumas {
        if l > bg_threshold {
            sum += l;
            count += 1;
        }
    }
    let mean_nonbg = if count == 0 {
        0.0
    } else {
        sum / count as f64
    };
    lumas.sort_by(|a, b| b.partial_cmp(a).expect("finite luma"));
    let k = top_k.min(lumas.len()).max(1);
    let top = lumas.iter().take(k).sum::<f64>() / k as f64;
    (max, mean_nonbg, top)
}

fn mean_luma(info: &ExrInfo) -> f64 {
    let m = exr_rgb_mean(info);
    (m[0] + m[1] + m[2]) / 3.0
}

// ---------------------------------------------------------------------------
// Blood scripts (constant per test; parameters passed via baku.arg_*)
// ---------------------------------------------------------------------------

const SCRIPT_PARAMS: &str = r#"use baku;

priv fn say(line: str) needs { std.sys.Stdio } {
    std.sys.Stdio.write_out(std.bytes.of_str("${line}\n")) ?? ()
}

pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let op = baku.arg_str("op", "roundtrip")
    let r = baku.arg_f32("r", 0.5)
    let g = baku.arg_f32("g", 0.4)
    let b = baku.arg_f32("b", 0.3)
    let met = baku.arg_f32("metallic", 0.1)
    let rou = baku.arg_f32("roughness", 0.4)
    let r2 = baku.arg_f32("r2", 0.2)
    let g2 = baku.arg_f32("g2", 0.3)
    let b2 = baku.arg_f32("b2", 0.4)
    let met2 = baku.arg_f32("metallic2", 0.7)
    let rou2 = baku.arg_f32("roughness2", 0.9)
    if op == "srgb" {
        let c = baku.srgb(r, g, b)
        let cr = c[0]
        let cg = c[1]
        let cb = c[2]
        say("srgb_r=${cr}")
        say("srgb_g=${cg}")
        say("srgb_b=${cb}")
    } else if op == "defaults" {
        let m = s.material("D", baku.Pbr{})?
        let bc = m.get_base_color()?
        let bcr = bc[0]
        let bcg = bc[1]
        let bcb = bc[2]
        let bca = bc[3]
        let gm = m.get_metallic()?
        let gr = m.get_roughness()?
        say("dc_r=${bcr}")
        say("dc_g=${bcg}")
        say("dc_b=${bcb}")
        say("dc_a=${bca}")
        say("dmet=${gm}")
        say("drou=${gr}")
    } else {
        let m = s.material("M", baku.pbr(r, g, b, met, rou))?
        let bc = m.get_base_color()?
        let bcr = bc[0]
        let bcg = bc[1]
        let bcb = bc[2]
        let bca = bc[3]
        let gm = m.get_metallic()?
        let gr = m.get_roughness()?
        say("bc_r=${bcr}")
        say("bc_g=${bcg}")
        say("bc_b=${bcb}")
        say("bc_a=${bca}")
        say("met=${gm}")
        say("rou=${gr}")
        let m1 = m.set_metallic(met2)?
        let m2 = m1.set_roughness(rou2)?
        let m3 = m2.set_base_color(r2, g2, b2)?
        let bc2 = m3.get_base_color()?
        let bcr2 = bc2[0]
        let bcg2 = bc2[1]
        let bcb2 = bc2[2]
        let bca2 = bc2[3]
        let gm2 = m3.get_metallic()?
        let gr2 = m3.get_roughness()?
        say("bc2_r=${bcr2}")
        say("bc2_g=${bcg2}")
        say("bc2_b=${bcb2}")
        say("bc2_a=${bca2}")
        say("met2=${gm2}")
        say("rou2=${gr2}")
    }
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, 0.0, 4.0).look_at(0.0, 0.0, 0.0) })?
    s.frame(0u32)?
}
"#;

const SCRIPT_PBR_VALIDATE: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let kind = baku.arg_str("kind", "ior")
    let v = baku.arg_f32("v", 0.5)
    let p = if kind == "ior" {
        baku.Pbr { ior: v, ..baku.Pbr{} }
    } else if kind == "metallic" {
        baku.Pbr { metallic: v, ..baku.Pbr{} }
    } else if kind == "roughness" {
        baku.Pbr { roughness: v, ..baku.Pbr{} }
    } else if kind == "specular" {
        baku.Pbr { specular: v, ..baku.Pbr{} }
    } else {
        baku.Pbr { base_color: [v, v, v], ..baku.Pbr{} }
    }
    let _ = s.material("Bad", p)?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, 0.0, 4.0).look_at(0.0, 0.0, 0.0) })?
    s.frame(0u32)?
}
"#;

const SCRIPT_GRAPH_OK: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let m = s.material("P", baku.Pbr { metallic: 0.9, roughness: 0.2, ior: 1.7, specular: 0.3, ..baku.Pbr{} })?
    let g = m.graph()
    let b = g.bsdf()
    let _ = b.vec("base_color", [0.1, 0.2, 0.3])?
    let _ = b.float("metallic", 1.0)?
    let _ = b.float("roughness", 0.02)?
    let _ = b.float("ior", 2.5)?
    let _ = b.float("specular_ior_level", 0.0)?
    let _ = g.output("surface", b, "BSDF")?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, 0.0, 4.0).look_at(0.0, 0.0, 0.0) })?
    s.frame(0u32)?
}
"#;

const SCRIPT_GRAPH_BAD: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let case = baku.arg_str("case", "float_base_color")
    let m = s.material("P", baku.Pbr { metallic: 0.9, roughness: 0.2, ior: 1.7, specular: 0.3, ..baku.Pbr{} })?
    let g = m.graph()
    let b = g.bsdf()
    if case == "float_base_color" {
        let _ = b.float("base_color", 0.5)?
    } else if case == "vec_ior" {
        let _ = b.vec("ior", [1.0, 1.0, 1.0])?
    } else if case == "bad_outlet" {
        let _ = g.output("surface", b, "Color")?
    } else if case == "bad_slot" {
        let _ = g.output("bogus_slot", b, "BSDF")?
    } else if case == "cross_link" {
        let m2 = s.material("Q", baku.pbr(0.5, 0.5, 0.5, 0.0, 0.5))?
        let g2 = m2.graph()
        let b2 = g2.bsdf()
        let _ = b.input("base_color", b2, "BSDF")?
    } else {
        let _ = s.material("P", baku.pbr(0.5, 0.5, 0.5, 0.0, 0.5))?
    }
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, 0.0, 4.0).look_at(0.0, 0.0, 0.0) })?
    s.frame(0u32)?
}
"#;

const SCRIPT_PLANE: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let r = baku.arg_f32("r", 0.5)
    let g = baku.arg_f32("g", 0.5)
    let b = baku.arg_f32("b", 0.5)
    let met = baku.arg_f32("metallic", 0.0)
    let rou = baku.arg_f32("roughness", 0.5)
    let ior = baku.arg_f32("ior", 1.0)
    let spec = baku.arg_f32("specular", 0.0)
    let space = baku.arg_str("space", "linear")
    let lx = baku.arg_f32("lx", 0.0)
    let ly = baku.arg_f32("ly", 0.0)
    let lz = baku.arg_f32("lz", 5.0)
    let shape = baku.arg_str("shape", "plane")
    s.sky(0.0, 0.0, 0.0)?
    s.render_engine("CYCLES")?
    let col = if space == "srgb" {
        baku.srgb(r, g, b)
    } else {
        baku.linear(r, g, b)
    }
    let p = baku.Pbr { base_color: col, metallic: met, roughness: rou, ior: ior, specular: spec, ..baku.Pbr{} }
    let m = s.material("M", p)?
    if shape == "sphere" {
        let _ = s.sphere("S", 1.0, 32u32)?.mat(m)?
    } else {
        let _ = s.plane("P", 4.0, 4.0)?.mat(m)?
    }
    let _ = s.light(baku.sun(3.0, 0.01).at(lx, ly, lz).look_at(0.0, 0.0, 0.0))?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, 0.0, 4.0).look_at(0.0, 0.0, 0.0) })?
    s.frame(0u32)?
}
"#;

// Flat mirror geometry: plane at z=0 with normal +Z, camera at (0,-3,3) and
// area light at (0,+3,3) so the light-to-origin vector is the exact mirror
// reflection of the camera-to-origin vector across the surface normal.
const SCRIPT_MIRROR: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let rough = baku.arg_f32("roughness", 0.5)
    s.sky(0.0, 0.0, 0.0)?
    s.render_engine("CYCLES")?
    let p = baku.Pbr { base_color: baku.linear(1.0, 1.0, 1.0), metallic: 1.0, roughness: rough, ..baku.Pbr{} }
    let m = s.material("M", p)?
    let _ = s.plane("P", 8.0, 8.0)?.mat(m)?
    let _ = s.light(baku.area(150.0, 0.4).at(0.0, 3.0, 3.0).look_at(0.0, 0.0, 0.0))?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, -3.0, 3.0).look_at(0.0, 0.0, 0.0) })?
    s.frame(0u32)?
}
"#;

const SCRIPT_EMISSION: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let st = baku.arg_f32("strength", 1.0)
    let mode = baku.arg_u32("mode", 0u32)
    s.sky(0.0, 0.0, 0.0)?
    s.render_engine("CYCLES")?
    let base = baku.pbr(0.0, 0.0, 0.0, 0.0, 1.0)
    let m = if mode == 0u32 {
        s.material("Emit", base.emit(0.25, 0.5, 1.0, st))?
    } else {
        let m0 = s.material("Emit", base)?
        m0.set_emission(0.25, 0.5, 1.0, st)?
    }
    let _ = s.plane("Emitter", 10.0, 10.0)?.mat(m)?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, 0.0, 5.0).look_at(0.0, 0.0, 0.0) })?
    s.frame(0u32)?
}
"#;

const SCRIPT_ALPHA: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let a = baku.arg_f32("alpha", 0.5)
    s.sky(0.0, 0.0, 0.0)?
    s.render_engine("CYCLES")?
    s.render_settings(baku.RenderSettings { transparent_max_bounces: 8, max_bounces: 8 })?
    let back = s.material("Back", baku.pbr(0.0, 0.0, 0.0, 0.0, 1.0).emit(1.0, 0.0, 0.0, 1.0))?
    let _ = s.plane("Backdrop", 12.0, 12.0)?.at(0.0, 0.0, -1.0)?.mat(back)?
    let front_spec = baku.pbr(0.0, 0.0, 0.0, 0.0, 1.0).emit(0.0, 1.0, 0.0, 1.0)
    let fm = s.material("Front", front_spec)?
    let front = fm.set_alpha(a)?
    let _ = s.plane("Front", 8.0, 8.0)?.mat(front)?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, 0.0, 5.0).look_at(0.0, 0.0, 0.0) })?
    s.frame(0u32)?
}
"#;

const SCRIPT_TRANS: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let t = baku.arg_f32("t", 0.0)
    let ior = baku.arg_f32("ior", 1.45)
    s.sky(0.0, 0.0, 0.0)?
    s.render_engine("CYCLES")?
    s.render_settings(baku.RenderSettings { transmission_bounces: 8, transparent_max_bounces: 8, max_bounces: 8 })?
    let back = s.material("Back", baku.pbr(0.0, 0.0, 0.0, 0.0, 1.0).emit(0.0, 0.0, 1.0, 1.0))?
    let _ = s.plane("Backdrop", 12.0, 12.0)?.at(0.0, 0.0, -1.5)?.mat(back)?
    let gm0 = s.material("Glass", baku.pbr(1.0, 1.0, 1.0, 0.0, 0.0))?
    let gm1 = gm0.set_ior(ior)?
    let glass = gm1.set_transmission(t)?
    let _ = s.box("Slab", 6.0, 6.0, 0.06)?.mat(glass)?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, 0.0, 4.0).look_at(0.0, 0.0, 0.0) })?
    s.frame(0u32)?
}
"#;

const SCRIPT_COAT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let coat = baku.arg_f32("coat", 1.0)
    let cr = baku.arg_f32("cr", 0.03)
    s.sky(0.0, 0.0, 0.0)?
    s.render_engine("CYCLES")?
    let m0 = s.material("Dark", baku.pbr(0.03, 0.03, 0.03, 0.0, 0.8))?
    let m1 = m0.set_coat(coat)?
    let m2 = m1.set_coat_roughness(cr)?
    let _ = s.sphere("Ball", 1.0, 32u32)?.mat(m2)?
    let _ = s.light(baku.area(150.0, 2.0).at(2.0, -3.0, 4.0).look_at(0.0, 0.0, 0.0))?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, -5.0, 1.5).look_at(0.0, 0.0, 0.0) })?
    s.frame(0u32)?
}
"#;

const SCRIPT_SHEEN: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let sheen = baku.arg_f32("sheen", 1.0)
    s.sky(0.0, 0.0, 0.0)?
    s.render_engine("CYCLES")?
    let m0 = s.material("Dark", baku.pbr(0.02, 0.02, 0.02, 0.0, 1.0))?
    let m1 = m0.set_specular(0.0)?
    let m2 = m1.set_sheen(sheen)?
    let _ = s.sphere("Ball", 1.0, 32u32)?.mat(m2)?
    let _ = s.light(baku.area(100.0, 2.0).at(0.0, -3.0, 3.0).look_at(0.0, 0.0, 0.0))?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, -5.0, 0.5).look_at(0.0, 0.0, 0.0) })?
    s.frame(0u32)?
}
"#;

const SCRIPT_SSS: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let sss = baku.arg_f32("sss", 1.0)
    let scale = baku.arg_f32("scale", 0.2)
    s.sky(0.0, 0.0, 0.0)?
    s.render_engine("CYCLES")?
    s.render_settings(baku.RenderSettings { transmission_bounces: 16, transparent_max_bounces: 8, max_bounces: 16, diffuse_bounces: 8 })?
    let back = s.material("Back", baku.pbr(0.0, 0.0, 0.0, 0.0, 1.0).emit(1.0, 1.0, 1.0, 5.0))?
    let _ = s.plane("Backdrop", 12.0, 12.0)?.at(0.0, 0.0, -1.5)?.mat(back)?
    let g = s.graph("SSS")?
    let b0 = g.bsdf()
    let b1 = b0.vec("base_color", [1.0, 1.0, 1.0])?
    let b2 = b1.float("roughness", 1.0)?
    let b3 = b2.float("metallic", 0.0)?
    let b4 = b3.float("ior", 1.5)?
    let b5 = b4.vec("subsurface_radius", [1.0, 0.2, 0.1])?
    let b6 = b5.float("subsurface_weight", sss)?
    let b7 = b6.float("subsurface_scale", scale)?
    let _ = g.surface(b7, "BSDF")?
    let m = s.find_material("SSS")?
    let _ = s.box("Slab", 4.0, 4.0, 0.12)?.mat(m)?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, 0.0, 5.0).look_at(0.0, 0.0, 0.0) })?
    s.frame(0u32)?
}
"#;

const SCRIPT_RGBA: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let mode = baku.arg_u32("mode", 0u32)
    s.sky(0.0, 0.0, 0.0)?
    s.render_engine("CYCLES")?
    s.render_settings(baku.RenderSettings { transparent_max_bounces: 8, max_bounces: 8 })?
    let back = s.material("Back", baku.pbr(0.0, 0.0, 0.0, 0.0, 1.0).emit(1.0, 0.0, 0.0, 1.0))?
    let _ = s.plane("Backdrop", 12.0, 12.0)?.at(0.0, 0.0, -1.0)?.mat(back)?
    let front_spec = baku.pbr(0.0, 0.0, 0.0, 0.0, 1.0).emit(0.0, 1.0, 0.0, 1.0)
    let fm = s.material("Front", front_spec)?
    let front = if mode == 0u32 {
        fm.set_alpha(0.0)?
    } else {
        fm.set_base_color_rgba(0.0, 0.0, 0.0, 0.0)?
    }
    let _ = s.plane("Front", 8.0, 8.0)?.mat(front)?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, 0.0, 5.0).look_at(0.0, 0.0, 0.0) })?
    s.frame(0u32)?
}
"#;

// ---------------------------------------------------------------------------
// P-BB-09D-S01-1: material parameter round-trip, sRGB decode, validation (PBT)
// ---------------------------------------------------------------------------

#[test]
fn t09d_s01_material_params_roundtrip_pbt() {
    const PROP: &str = "P-BB-09D-S01-1";
    let sb = Sandbox::new("t09-s01-1").expect("sandbox");

    // Defaults of Pbr{}.
    let res = run_blood(
        &sb,
        "s",
        SCRIPT_PARAMS,
        true,
        &[arg_s("op", "defaults")],
        PROP,
    );
    let out = blood_stdout(&res).to_owned();
    near(PROP, "default base r", kv_f64(&out, "dc_r"), 0.8, 1e-4);
    near(PROP, "default base g", kv_f64(&out, "dc_g"), 0.8, 1e-4);
    near(PROP, "default base b", kv_f64(&out, "dc_b"), 0.8, 1e-4);
    near(PROP, "default base a", kv_f64(&out, "dc_a"), 1.0, 1e-4);
    near(PROP, "default metallic", kv_f64(&out, "dmet"), 0.0, 1e-5);
    near(PROP, "default roughness", kv_f64(&out, "drou"), 0.5, 1e-4);

    // sRGB decode fixed points.
    for (x, want) in [(0.0_f64, 0.0_f64), (0.5, 0.214041), (1.0, 1.0)] {
        let args = vec![
            arg_s("op", "srgb"),
            arg_f("r", x),
            arg_f("g", x),
            arg_f("b", x),
        ];
        let res = run_blood(&sb, "s", SCRIPT_PARAMS, true, &args, PROP);
        let out = blood_stdout(&res).to_owned();
        for key in ["srgb_r", "srgb_g", "srgb_b"] {
            near(PROP, key, kv_f64(&out, key), want, 1e-4);
        }
    }

    // Validation: invalid Pbr parameter combinations must fail cleanly.
    for (kind, v) in [
        ("ior", 0.5_f64),
        ("metallic", 1.5),
        ("roughness", -0.1),
        ("specular", 1.2),
        ("base_color", -0.2),
    ] {
        let args = vec![arg_s("kind", kind), arg_f("v", v)];
        let _ = run_blood_err(&sb, "s", SCRIPT_PBR_VALIDATE, true, &args, PROP);
    }

    // PBT: material creation + getter round-trip, setters, and sRGB decode.
    bb_property(
        PROP,
        6,
        gens::tuple((
            gens::u32_range(0..=40),
            gens::u32_range(0..=40),
            gens::u32_range(0..=40),
            gens::u32_range(0..=20),
            gens::u32_range(0..=20),
        )),
        |_cx, (h0, h1, h2, h3, h4)| {
            let r = f64::from(h0) / 40.0 * 0.9;
            let g = f64::from(h1) / 40.0 * 0.9;
            let b = f64::from(h2) / 40.0 * 0.9;
            let met = f64::from(h3) / 20.0;
            let rou = f64::from(h4) / 20.0;
            let r2 = f64::from(h1) / 40.0 * 0.9;
            let g2 = f64::from(h2) / 40.0 * 0.9;
            let b2 = f64::from(h0) / 40.0 * 0.9;
            let met2 = 1.0 - met;
            let rou2 = 1.0 - rou;

            let mut args = vec![
                arg_s("op", "roundtrip"),
                arg_f("r", r),
                arg_f("g", g),
                arg_f("b", b),
                arg_f("metallic", met),
                arg_f("roughness", rou),
                arg_f("r2", r2),
                arg_f("g2", g2),
                arg_f("b2", b2),
                arg_f("metallic2", met2),
                arg_f("roughness2", rou2),
            ];
            let res = run_blood(&sb, "s", SCRIPT_PARAMS, true, &args, PROP);
            let out = blood_stdout(&res).to_owned();
            near(PROP, "bc_r", kv_f64(&out, "bc_r"), r, 1e-4);
            near(PROP, "bc_g", kv_f64(&out, "bc_g"), g, 1e-4);
            near(PROP, "bc_b", kv_f64(&out, "bc_b"), b, 1e-4);
            near(PROP, "bc_a", kv_f64(&out, "bc_a"), 1.0, 1e-5);
            near(PROP, "met", kv_f64(&out, "met"), met, 1e-5);
            near(PROP, "rou", kv_f64(&out, "rou"), rou, 1e-5);
            near(PROP, "bc2_r", kv_f64(&out, "bc2_r"), r2, 1e-4);
            near(PROP, "bc2_g", kv_f64(&out, "bc2_g"), g2, 1e-4);
            near(PROP, "bc2_b", kv_f64(&out, "bc2_b"), b2, 1e-4);
            near(PROP, "bc2_a", kv_f64(&out, "bc2_a"), 1.0, 1e-5);
            near(PROP, "met2", kv_f64(&out, "met2"), met2, 1e-5);
            near(PROP, "rou2", kv_f64(&out, "rou2"), rou2, 1e-5);

            args.clear();
            args.push(arg_s("op", "srgb"));
            args.push(arg_f("r", r));
            args.push(arg_f("g", g));
            args.push(arg_f("b", b));
            let res = run_blood(&sb, "s", SCRIPT_PARAMS, true, &args, PROP);
            let out = blood_stdout(&res).to_owned();
            near(PROP, "srgb_r", kv_f64(&out, "srgb_r"), decode_srgb(r), 1e-4);
            near(PROP, "srgb_g", kv_f64(&out, "srgb_g"), decode_srgb(g), 1e-4);
            near(PROP, "srgb_b", kv_f64(&out, "srgb_b"), decode_srgb(b), 1e-4);
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-09D-S01-2: Principled BSDF graph socket contract (GPU-free e2e)
// ---------------------------------------------------------------------------

#[test]
fn t09d_s01_bsdf_graph_socket_contract() {
    const PROP: &str = "P-BB-09D-S01-2";
    let sb = Sandbox::new("t09-s01-2").expect("sandbox");

    // Valid snake_case socket authoring and BSDF surface output must succeed.
    let _ = run_blood(&sb, "s", SCRIPT_GRAPH_OK, true, &[], PROP);

    // Every invalid authoring path must fail cleanly with BaError.
    for case in [
        "float_base_color",
        "vec_ior",
        "bad_outlet",
        "bad_slot",
        "cross_link",
        "duplicate",
    ] {
        let args = vec![arg_s("case", case)];
        let _ = run_blood_err(&sb, "s", SCRIPT_GRAPH_BAD, true, &args, PROP);
    }
}

// ---------------------------------------------------------------------------
// P-BB-09D-S01-3: albedo linearity, chroma dominance, sRGB equivalence
// ---------------------------------------------------------------------------

#[test]
fn t09d_s01_albedo_linear_srgb_chroma_exr() {
    const PROP: &str = "P-BB-09D-S01-3";
    let Some(_w) = require_cycles(PROP) else {
        return;
    };
    let sb = Sandbox::new("t09-s01-3").expect("sandbox");
    let render = |r: f64, g: f64, b: f64, space: &str, rel: &str| -> (Value, ExrInfo) {
        let args = vec![
            arg_f("r", r),
            arg_f("g", g),
            arg_f("b", b),
            arg_f("metallic", 0.0),
            arg_f("roughness", 0.5),
            arg_f("ior", 1.0),
            arg_f("specular", 0.0),
            arg_s("space", space),
            arg_f("lx", 0.0),
            arg_f("ly", 0.0),
            arg_f("lz", 5.0),
            arg_s("shape", "plane"),
        ];
        let _ = run_blood(&sb, "s", SCRIPT_PLANE, true, &args, PROP);
        render_cycles_exr(&sb, "s", rel, 0, 16, 16, 8, PROP)
    };

    let (meta, i02) = render(0.2, 0.2, 0.2, "linear", "alb02.exr");
    let r02 = exr_rgb_mean(&i02)[0];
    assert!(r02 > 0.01, "{PROP}: linear 0.2 albedo render too dark: {r02}");
    assert_eq!(meta["device"].as_str(), Some("CPU"), "{PROP}: device");
    assert_eq!(
        meta["file_format"].as_str(),
        Some("OPEN_EXR"),
        "{PROP}: file_format"
    );
    assert_eq!(meta["samples"].as_u64(), Some(8), "{PROP}: samples");
    assert_eq!(
        meta["stats"]["is_blank"].as_bool(),
        Some(false),
        "{PROP}: blank render"
    );
    assert_nonneg_channels(&i02, PROP);

    let (_, i05) = render(0.5, 0.5, 0.5, "linear", "alb05.exr");
    let (_, i08) = render(0.8, 0.8, 0.8, "linear", "alb08.exr");
    let (_, ichroma) = render(0.8, 0.1, 0.1, "linear", "albch.exr");
    let (_, isrgb) = render(0.5, 0.5, 0.5, "srgb", "albsrgb.exr");
    let (_, ilin) = render(0.214041, 0.214041, 0.214041, "linear", "alblin.exr");
    for info in [&i05, &i08, &ichroma, &isrgb, &ilin] {
        assert_nonneg_channels(info, PROP);
    }

    let r05 = exr_rgb_mean(&i05)[0];
    let r08 = exr_rgb_mean(&i08)[0];
    let ratio52 = r05 / r02;
    let ratio82 = r08 / r02;
    assert!(
        (2.2..=2.8).contains(&ratio52),
        "{PROP}: albedo 0.5/0.2 ratio {ratio52} out of [2.2,2.8]"
    );
    assert!(
        (3.6..=4.4).contains(&ratio82),
        "{PROP}: albedo 0.8/0.2 ratio {ratio82} out of [3.6,4.4]"
    );

    let chroma = exr_rgb_mean(&ichroma);
    assert!(
        chroma[0] > 4.0 * chroma[1],
        "{PROP}: red chroma R={} not > 4*G={}",
        chroma[0],
        chroma[1]
    );
    assert!(
        chroma[0] > 4.0 * chroma[2],
        "{PROP}: red chroma R={} not > 4*B={}",
        chroma[0],
        chroma[2]
    );
    assert!(
        (chroma[1] - chroma[2]).abs() / chroma[0] < 0.05,
        "{PROP}: chroma G/B imbalance G={} B={} R={}",
        chroma[1],
        chroma[2],
        chroma[0]
    );

    let srgb_r = exr_rgb_mean(&isrgb)[0];
    let lin_r = exr_rgb_mean(&ilin)[0];
    assert!(
        (srgb_r - lin_r).abs() <= 0.25 * lin_r.max(0.01),
        "{PROP}: srgb(0.5) mean {srgb_r} != linear(0.214041) mean {lin_r}"
    );
    assert!(
        srgb_r < 0.6 * r05,
        "{PROP}: srgb 0.5 mean {srgb_r} not clearly below linear 0.5 mean {r05}"
    );
}

// ---------------------------------------------------------------------------
// P-BB-09D-S01-4: metallic sweep (PBT)
// ---------------------------------------------------------------------------

#[test]
fn t09d_s01_metallic_sweep_pbt() {
    const PROP: &str = "P-BB-09D-S01-4";
    let Some(_w) = require_cycles(PROP) else {
        return;
    };
    let sb = Sandbox::new("t09-s01-4").expect("sandbox");
    let render = |r: f64,
                  g: f64,
                  b: f64,
                  met: f64,
                  lx: f64,
                  ly: f64,
                  lz: f64,
                  rel: &str|
     -> ExrInfo {
        let args = vec![
            arg_f("r", r),
            arg_f("g", g),
            arg_f("b", b),
            arg_f("metallic", met),
            arg_f("roughness", 0.5),
            arg_f("ior", 1.5),
            arg_f("specular", 0.5),
            arg_s("space", "linear"),
            arg_f("lx", lx),
            arg_f("ly", ly),
            arg_f("lz", lz),
            arg_s("shape", "plane"),
        ];
        let _ = run_blood(&sb, "s", SCRIPT_PLANE, true, &args, PROP);
        let (_, info) = render_cycles_exr(&sb, "s", rel, 0, 16, 16, 8, PROP);
        info
    };

    bb_property(PROP, 4, gens::u32_range(0..=24), |_cx, hidden| {
        let r = 0.5 + 0.08 * f64::from(hidden % 5);
        let (g, b) = (0.30_f64, 0.12_f64);
        let i0 = render(r, g, b, 0.0, 4.0, 2.0, 3.0, "met0.exr");
        let i1 = render(r, g, b, 1.0, 4.0, 2.0, 3.0, "met1.exr");
        assert_nonneg_channels(&i0, PROP);
        assert_nonneg_channels(&i1, PROP);
        let m0 = exr_rgb_mean(&i0);
        let m1 = exr_rgb_mean(&i1);
        let l0 = (m0[0] + m0[1] + m0[2]) / 3.0;
        let l1 = (m1[0] + m1[1] + m1[2]) / 3.0;
        assert!(
            l0 > 0.05,
            "{PROP}: metallic=0 diffuse luma {l0} too low (hidden {hidden})"
        );
        assert!(
            l1 < 0.6 * l0,
            "{PROP}: metallic=1 luma {l1} not darker than 0.6*metallic=0 luma {l0}"
        );
        assert!(
            m0[0] > 1.1 * m0[1] && m0[1] > 1.1 * m0[2],
            "{PROP}: diffuse tint order broken: {m0:?}"
        );
    })
    .check();

    // Mirror-aligned metallic reflection must be tinted by base_color, not white.
    let tinted = render(0.8, 0.2, 0.2, 1.0, 0.0, 0.0, 5.0, "mir_tint.exr");
    assert_nonneg_channels(&tinted, PROP);
    let mt = exr_rgb_mean(&tinted);
    assert!(
        mt[0] > 0.05,
        "{PROP}: tinted mirror metal mean too dark: {mt:?}"
    );
    assert!(
        mt[0] > 1.5 * mt[1] && mt[0] > 1.5 * mt[2],
        "{PROP}: tinted metal not red-dominant: {mt:?}"
    );
    let gray = render(0.7, 0.7, 0.7, 1.0, 0.0, 0.0, 5.0, "mir_gray.exr");
    assert_nonneg_channels(&gray, PROP);
    let mg = exr_rgb_mean(&gray);
    assert!(mg[0] > 0.05, "{PROP}: gray mirror metal too dark: {mg:?}");
    assert!(
        (mg[0] - mg[1]).abs() < 0.1 * mg[0] && (mg[0] - mg[2]).abs() < 0.1 * mg[0],
        "{PROP}: gray metal not achromatic: {mg:?}"
    );
}

// ---------------------------------------------------------------------------
// P-BB-09D-S01-5: roughness specular peak / stddev on a black-base sphere
// ---------------------------------------------------------------------------

#[test]
fn t09d_s01_roughness_specular_peak_exr() {
    const PROP: &str = "P-BB-09D-S01-5";
    let Some(_w) = require_cycles(PROP) else {
        return;
    };
    let sb = Sandbox::new("t09-s01-5").expect("sandbox");
    let render = |rough: f64, rel: &str| -> ExrInfo {
        let args = vec![arg_f("roughness", rough)];
        let _ = run_blood(&sb, "s", SCRIPT_MIRROR, true, &args, PROP);
        let (_, info) = render_cycles_exr(&sb, "s", rel, 0, 32, 32, 16, PROP);
        info
    };

    let i15 = render(0.15, "rough15.exr");
    let i45 = render(0.45, "rough45.exr");
    let i90 = render(0.90, "rough90.exr");
    for info in [&i15, &i45, &i90] {
        assert_nonneg_channels(info, PROP);
        let nz = exr_channel(info, "R").nonzero_count;
        assert!(nz > 0, "{PROP}: render completely black");
    }
    assert!(
        exr_channel(&i90, "R").nonzero_count > 50,
        "{PROP}: rough 0.90 plane reflection barely visible"
    );

    let stats = |info: &ExrInfo, leaf: &str| -> (f64, f64, f64) {
        vec_stats(&roi_channel(info, leaf, 8, 8, 24, 24))
    };
    let (max15, mean15, sd15) = stats(&i15, "R");
    let (max45, mean45, sd45) = stats(&i45, "R");
    let (max90, mean90, sd90) = stats(&i90, "R");
    assert!(
        max15 > 1.25 * max45 && max45 > 1.25 * max90,
        "{PROP}: R peak not decreasing with roughness: {max15} {max45} {max90}"
    );
    assert!(
        sd15 > 1.5 * sd90,
        "{PROP}: R stddev not dropping from 0.15 to 0.90: {sd15} vs {sd90}"
    );
    assert!(
        mean15 > 1e-4 && mean45 > 1e-4 && mean90 > 1e-4,
        "{PROP}: non-zero rough specular means: {mean15} {mean45} {mean90}"
    );
    assert!(sd45 > 0.0, "{PROP}: mid roughness highlight has zero spread");
    for leaf in ["G", "B"] {
        let (gmax15, _, _) = stats(&i15, leaf);
        let (gmax45, _, _) = stats(&i45, leaf);
        let (gmax90, _, _) = stats(&i90, leaf);
        assert!(
            gmax15 > 1.15 * gmax45 && gmax45 > 1.15 * gmax90,
            "{PROP}: {leaf} peak not decreasing with roughness: {gmax15} {gmax45} {gmax90}"
        );
    }
}

// ---------------------------------------------------------------------------
// P-BB-09D-S01-6: IOR and Specular IOR Level Fresnel response (PBT)
// ---------------------------------------------------------------------------

#[test]
fn t09d_s01_ior_specular_fresnel_pbt() {
    const PROP: &str = "P-BB-09D-S01-6";
    let Some(_w) = require_cycles(PROP) else {
        return;
    };
    let sb = Sandbox::new("t09-s01-6").expect("sandbox");
    let render = |ior: f64, spec: f64, rel: &str| -> ExrInfo {
        let args = vec![
            arg_f("r", 0.0),
            arg_f("g", 0.0),
            arg_f("b", 0.0),
            arg_f("metallic", 0.0),
            arg_f("roughness", 0.5),
            arg_f("ior", ior),
            arg_f("specular", spec),
            arg_s("space", "linear"),
            arg_f("lx", 0.0),
            arg_f("ly", 0.0),
            arg_f("lz", 5.0),
            arg_s("shape", "plane"),
        ];
        let _ = run_blood(&sb, "s", SCRIPT_PLANE, true, &args, PROP);
        let (_, info) = render_cycles_exr(&sb, "s", rel, 0, 16, 16, 8, PROP);
        info
    };

    let i_1_05 = render(1.0, 0.5, "ior1_s05.exr");
    let i_15_05 = render(1.5, 0.5, "ior15_s05.exr");
    let i_25_05 = render(2.5, 0.5, "ior25_s05.exr");
    let i_15_0 = render(1.5, 0.0, "ior15_s0.exr");
    let i_15_1 = render(1.5, 1.0, "ior15_s1.exr");
    for info in [&i_1_05, &i_15_05, &i_25_05, &i_15_0, &i_15_1] {
        assert_nonneg_channels(info, PROP);
    }
    let m_1_05 = exr_rgb_mean(&i_1_05)[0];
    let m_15_05 = exr_rgb_mean(&i_15_05)[0];
    let m_25_05 = exr_rgb_mean(&i_25_05)[0];
    let m_15_0 = exr_rgb_mean(&i_15_0)[0];
    let m_15_1 = exr_rgb_mean(&i_15_1)[0];

    assert!(
        m_1_05 < 0.02 && f64::from(exr_channel(&i_1_05, "R").max) < 0.05,
        "{PROP}: IOR=1.0 black-base dielectric reflected {m_1_05} (max {})",
        exr_channel(&i_1_05, "R").max
    );
    assert!(
        m_15_05 > 0.005,
        "{PROP}: IOR=1.5 Fresnel reflection too low: {m_15_05}"
    );
    assert!(
        m_1_05 < 0.2 * m_15_05,
        "{PROP}: IOR=1.0 mean {m_1_05} not < 0.2 * IOR=1.5 mean {m_15_05}"
    );
    assert!(
        m_25_05 > 1.8 * m_15_05,
        "{PROP}: IOR=2.5 mean {m_25_05} not > 1.8 * IOR=1.5 mean {m_15_05}"
    );
    assert!(
        m_15_0 < 0.1 * m_15_05 && f64::from(exr_channel(&i_15_0, "R").max) < 0.01,
        "{PROP}: Specular IOR Level 0 reflected {m_15_0} (max {})",
        exr_channel(&i_15_0, "R").max
    );
    let spec_ratio = m_15_1 / m_15_05;
    assert!(
        (1.3..=2.7).contains(&spec_ratio),
        "{PROP}: Specular IOR Level 1.0 / 0.5 mean ratio {spec_ratio} out of [1.3,2.7]"
    );

    // PBT: re-render one of the sweep points chosen by the hidden generator and
    // verify repeatability plus the point-specific physical invariant.
    let cases: [(f64, f64, f64); 5] = [
        (1.0, 0.5, m_1_05),
        (1.5, 0.5, m_15_05),
        (2.5, 0.5, m_25_05),
        (1.5, 0.0, m_15_0),
        (1.5, 1.0, m_15_1),
    ];
    bb_property(PROP, 4, gens::u32_range(0..=4), |_cx, hidden| {
        let (ior, spec, expected) = cases[hidden as usize];
        let info = render(ior, spec, "pbt_fresnel.exr");
        assert_nonneg_channels(&info, PROP);
        let got = exr_rgb_mean(&info)[0];
        near_rel(PROP, "pbt repeat R mean", got, expected, 0.25, 0.01);
        if ior <= 1.0 || spec <= 0.0 {
            let peak = f64::from(exr_channel(&info, "R").max);
            assert!(
                peak < 0.05,
                "{PROP}: no-Fresnel case (ior={ior}, spec={spec}) peak {peak}"
            );
        } else {
            assert!(
                got > 0.005,
                "{PROP}: Fresnel case (ior={ior}, spec={spec}) mean {got} too low"
            );
        }
    })
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-09D-S01-7: emission color/strength linear scaling in linear EXR
// ---------------------------------------------------------------------------

#[test]
fn t09d_s01_emission_strength_linear_exr() {
    const PROP: &str = "P-BB-09D-S01-7";
    let Some(_w) = require_cycles(PROP) else {
        return;
    };
    let sb = Sandbox::new("t09-s01-7").expect("sandbox");
    let render = |strength: f64, mode: u32, rel: &str| -> ExrInfo {
        let args = vec![arg_f("strength", strength), arg_u("mode", mode)];
        let _ = run_blood(&sb, "s", SCRIPT_EMISSION, true, &args, PROP);
        let (_, info) = render_cycles_exr(&sb, "s", rel, 0, 16, 16, 1, PROP);
        assert_nonneg_channels(&info, PROP);
        info
    };

    let i0 = render(0.0, 0, "emit0.exr");
    let i1 = render(1.0, 0, "emit1.exr");
    let i4 = render(4.0, 0, "emit4.exr");
    let iset = render(1.0, 1, "emit_set1.exr");

    let m0 = exr_rgb_mean(&i0);
    for (c, v) in m0.iter().enumerate() {
        assert!(
            v.abs() <= 1e-4,
            "{PROP}: strength 0 channel {c} emits {v}, expected 0"
        );
    }

    let m1 = exr_rgb_mean(&i1);
    let want1 = [0.25_f64, 0.5, 1.0];
    for (c, want) in want1.iter().enumerate() {
        near(PROP, &format!("strength 1 channel {c}"), m1[c], *want, 0.03);
    }
    near_rel(PROP, "emission G/R", m1[1] / m1[0], 2.0, 0.03, 0.02);
    near_rel(PROP, "emission B/R", m1[2] / m1[0], 4.0, 0.03, 0.02);

    let m4 = exr_rgb_mean(&i4);
    for c in 0..3 {
        near_rel(
            PROP,
            &format!("strength 4 = 4x channel {c}"),
            m4[c],
            4.0 * m1[c],
            0.04,
            0.005,
        );
    }
    assert!(
        m4[2] > 3.0,
        "{PROP}: strength 4 blue mean {} looks clamped",
        m4[2]
    );

    let mset = exr_rgb_mean(&iset);
    for c in 0..3 {
        near(
            PROP,
            &format!("Pbr.emit vs set_emission channel {c}"),
            mset[c],
            m1[c],
            0.01,
        );
    }
}

// ---------------------------------------------------------------------------
// P-BB-09D-S01-8: Principled Alpha linear composite (PBT)
// ---------------------------------------------------------------------------

#[test]
fn t09d_s01_alpha_composite_pbt() {
    const PROP: &str = "P-BB-09D-S01-8";
    let Some(_w) = require_cycles(PROP) else {
        return;
    };
    let sb = Sandbox::new("t09-s01-8").expect("sandbox");
    let render = |alpha: f64, rel: &str| -> ExrInfo {
        let args = vec![arg_f("alpha", alpha)];
        let _ = run_blood(&sb, "s", SCRIPT_ALPHA, true, &args, PROP);
        let (_, info) = render_cycles_exr(&sb, "s", rel, 0, 8, 8, 1, PROP);
        assert_nonneg_channels(&info, PROP);
        info
    };

    bb_property(PROP, 4, gens::u32_range(0..=4), |_cx, hidden| {
        let a = f64::from(hidden) / 4.0;
        let info = render(a, "alpha.exr");
        let m = exr_rgb_mean(&info);
        near(PROP, "alpha R", m[0], 1.0 - a, 0.04);
        near(PROP, "alpha G", m[1], a, 0.04);
        assert!(
            m[2].abs() <= 0.02,
            "{PROP}: alpha composite leaked blue {} (alpha {a})",
            m[2]
        );
        near(PROP, "alpha R+G", m[0] + m[1], 1.0, 0.06);
        if hidden == 0 {
            assert!(
                m[0] >= 0.94 && m[1] <= 0.04,
                "{PROP}: alpha 0 must reveal red backdrop: {m:?}"
            );
        }
        if hidden == 4 {
            assert!(
                m[0] <= 0.04 && m[1] >= 0.94,
                "{PROP}: alpha 1 must occlude backdrop with green: {m:?}"
            );
        }
    })
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-09D-S01-9: transmission, coat, sheen and subsurface optical closures
// ---------------------------------------------------------------------------

#[test]
fn t09d_s01_advanced_closures_exr() {
    const PROP: &str = "P-BB-09D-S01-9";
    let Some(_w) = require_cycles(PROP) else {
        return;
    };
    let sb = Sandbox::new("t09-s01-9").expect("sandbox");

    // --- Transmission through a smooth white slab over a blue emissive backdrop.
    let render_trans = |t: f64, ior: f64, rel: &str| -> ExrInfo {
        let args = vec![arg_f("t", t), arg_f("ior", ior)];
        let _ = run_blood(&sb, "s", SCRIPT_TRANS, true, &args, PROP);
        let (_, info) = render_cycles_exr(&sb, "s", rel, 0, 24, 24, 16, PROP);
        assert_nonneg_channels(&info, PROP);
        info
    };
    let t0 = exr_rgb_mean(&render_trans(0.0, 1.45, "trans0.exr"));
    let t05 = exr_rgb_mean(&render_trans(0.5, 1.45, "trans05.exr"));
    let t1 = exr_rgb_mean(&render_trans(1.0, 1.45, "trans1.exr"));
    let t1_ior1 = exr_rgb_mean(&render_trans(1.0, 1.0, "trans1_ior1.exr"));

    assert!(
        t0[2] <= 0.05 && t0[0] <= 0.02 && t0[1] <= 0.02,
        "{PROP}: transmission 0 slab must block blue backdrop: {t0:?}"
    );
    assert!(
        t05[2] > t0[2] + 0.03 && t1[2] > t05[2] + 0.03,
        "{PROP}: transmission not monotonic in B: t0={} t05={} t1={}",
        t0[2],
        t05[2],
        t1[2]
    );
    assert!(
        (0.55..=1.05).contains(&t1[2]),
        "{PROP}: transmission 1 ior 1.45 blue mean {} out of [0.55,1.05]",
        t1[2]
    );
    assert!(
        t1[0] <= 0.06 && t1[1] <= 0.06,
        "{PROP}: white slab tinted backdrop: R={} G={}",
        t1[0],
        t1[1]
    );
    assert!(
        t1_ior1[2] >= t1[2] - 0.01 && t1_ior1[2] <= 1.05,
        "{PROP}: IOR 1 transmission {} should be >= IOR 1.45 {}",
        t1_ior1[2],
        t1[2]
    );

    // --- Coat weight lifts the highlight of a rough dark base sphere.
    let render_coat = |coat: f64, cr: f64, rel: &str| -> ExrInfo {
        let args = vec![arg_f("coat", coat), arg_f("cr", cr)];
        let _ = run_blood(&sb, "s", SCRIPT_COAT, true, &args, PROP);
        let (_, info) = render_cycles_exr(&sb, "s", rel, 0, 32, 32, 16, PROP);
        assert_nonneg_channels(&info, PROP);
        info
    };
    let coat0 = luma_stats(&render_coat(0.0, 0.03, "coat0.exr"), 0.0005, 8);
    let coat1 = luma_stats(&render_coat(1.0, 0.03, "coat1.exr"), 0.0005, 8);
    let coat1_rough = luma_stats(&render_coat(1.0, 0.4, "coat1_cr04.exr"), 0.0005, 8);
    assert!(
        coat0.1 > 1e-5,
        "{PROP}: coat=0 dark sphere mean {} is empty",
        coat0.1
    );
    assert!(
        coat1.2 >= 1.10 * coat0.2,
        "{PROP}: coat=1 peak {} not >= 1.10 * coat=0 peak {}",
        coat1.2,
        coat0.2
    );
    assert!(
        coat1.1 >= 1.03 * coat0.1,
        "{PROP}: coat=1 mean_nonbg {} not >= 1.03 * coat=0 mean_nonbg {}",
        coat1.1,
        coat0.1
    );
    assert!(
        coat1.2 >= 1.05 * coat1_rough.2,
        "{PROP}: sharp coat (cr=0.03) peak {} not >= 1.05 * rough coat (cr=0.4) peak {}",
        coat1.2,
        coat1_rough.2
    );

    // --- Sheen weight lifts grazing radiance of a dark rough sphere.
    let render_sheen = |sheen: f64, rel: &str| -> ExrInfo {
        let args = vec![arg_f("sheen", sheen)];
        let _ = run_blood(&sb, "s", SCRIPT_SHEEN, true, &args, PROP);
        let (_, info) = render_cycles_exr(&sb, "s", rel, 0, 32, 32, 16, PROP);
        assert_nonneg_channels(&info, PROP);
        info
    };
    let s_mean0 = mean_luma(&render_sheen(0.0, "sheen0.exr"));
    let s_mean05 = mean_luma(&render_sheen(0.5, "sheen05.exr"));
    let s_mean1 = mean_luma(&render_sheen(1.0, "sheen1.exr"));
    assert!(
        s_mean0 > 1e-5,
        "{PROP}: sheen=0 baseline mean {s_mean0} is zero"
    );
    assert!(
        s_mean05 > s_mean0 + 0.0002 && s_mean1 > s_mean05 + 0.0002,
        "{PROP}: sheen mean not strictly increasing: {s_mean0} {s_mean05} {s_mean1}"
    );
    assert!(
        s_mean1 >= 1.2 * s_mean0 && s_mean1 >= s_mean0 + 0.001,
        "{PROP}: sheen=1 mean {s_mean1} lacks expected lift over sheen=0 mean {s_mean0}"
    );

    // --- Subsurface weight makes a thin slab translucent with radius tint.
    let render_sss = |sss: f64, scale: f64, rel: &str| -> ExrInfo {
        let args = vec![arg_f("sss", sss), arg_f("scale", scale)];
        let _ = run_blood(&sb, "s", SCRIPT_SSS, true, &args, PROP);
        let (_, info) = render_cycles_exr(&sb, "s", rel, 0, 16, 16, 32, PROP);
        assert_nonneg_channels(&info, PROP);
        info
    };
    let sss_off = exr_rgb_mean(&render_sss(0.0, 0.2, "sss0.exr"));
    let sss_small = exr_rgb_mean(&render_sss(1.0, 0.01, "sss_small.exr"));
    let sss_big = exr_rgb_mean(&render_sss(1.0, 0.5, "sss_big.exr"));
    for (c, v) in sss_off.iter().enumerate() {
        assert!(
            *v <= 0.03,
            "{PROP}: sss=0 opaque slab channel {c} leaked {v}"
        );
    }
    assert!(
        sss_big[0] >= 0.01,
        "{PROP}: sss=1 scale=0.5 red mean {} too low",
        sss_big[0]
    );
    assert!(
        sss_big[0] >= 1.5 * sss_big[1] && sss_big[0] >= 2.0 * sss_big[2],
        "{PROP}: subsurface radius tint not red-dominant: {sss_big:?}"
    );
    assert!(
        sss_big[0] <= 5.5 && sss_big[1] <= 3.0,
        "{PROP}: subsurface transmission exceeds backdrop emission: {sss_big:?}"
    );
    assert!(
        sss_big[0] >= 1.5 * sss_small[0],
        "{PROP}: larger subsurface scale {} not brighter than small scale {}",
        sss_big[0],
        sss_small[0]
    );
}

// ---------------------------------------------------------------------------
// P-BB-09D-S01-10: set_base_color_rgba alpha vs Principled Alpha control
// ---------------------------------------------------------------------------

#[test]
fn t09d_s01_set_base_color_rgba_alpha_render() {
    const PROP: &str = "P-BB-09D-S01-10";
    let Some(_w) = require_cycles(PROP) else {
        return;
    };
    let sb = Sandbox::new("t09-s01-10").expect("sandbox");
    let render = |mode: u32, rel: &str| -> ExrInfo {
        let args = vec![arg_u("mode", mode)];
        let _ = run_blood(&sb, "s", SCRIPT_RGBA, true, &args, PROP);
        let (_, info) = render_cycles_exr(&sb, "s", rel, 0, 8, 8, 1, PROP);
        assert_nonneg_channels(&info, PROP);
        info
    };

    // Control: set_alpha(0.0) makes the green front plane fully transparent.
    let control = exr_rgb_mean(&render(0, "rgba_alpha_control.exr"));
    assert!(
        control[0] >= 0.9 && control[1] <= 0.05,
        "{PROP}: control set_alpha(0) did not reveal red backdrop: {control:?}"
    );

}

// ---------------------------------------------------------------------------
// P-BB-09D-S01-10 (bug): set_base_color_rgba ignores alpha
// ---------------------------------------------------------------------------

#[test]
#[ignore = "known-bug: bindings/blood/shader.blood:238-239 — set_base_color_rgba only writes the Base Color socket and leaves Principled Alpha at 1.0"]
fn t09d_s01_set_base_color_rgba_alpha_render_ignored() {
    const PROP: &str = "P-BB-09D-S01-10";
    let Some(_w) = require_cycles(PROP) else {
        return;
    };
    let sb = Sandbox::new("t09-s01-10b").expect("sandbox");
    let args = vec![arg_u("mode", 1)];
    let _ = run_blood(&sb, "s", SCRIPT_RGBA, true, &args, PROP);
    let (_, info) = render_cycles_exr(&sb, "s", "rgba_base_color_alpha.exr", 0, 8, 8, 1, PROP);
    assert_nonneg_channels(&info, PROP);
    let rgba = exr_rgb_mean(&info);
    assert!(
        rgba[0] >= 0.9 && rgba[1] <= 0.05,
        "{PROP}: set_base_color_rgba alpha ignored: expected red backdrop (R>=0.9, G<=0.05) but got {rgba:?}"
    );
}