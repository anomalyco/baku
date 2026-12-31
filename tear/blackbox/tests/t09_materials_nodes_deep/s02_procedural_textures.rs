//! T09 deep submodule S02: procedural texture nodes through Cycles CPU EXR.
//! Every test drives a real Blood material graph and a Cycles CPU render.

use crate::common::{
    arg_f, arg_i, arg_s, blood_stdout, exr_channel, exr_rgb_mean, exr_rgb_stddev,
    render_cycles_exr, rpc_ok, run_blood, run_blood_err,
};
use ba_tear_bb::oracles::ExrInfo;
use ba_tear_bb::{Sandbox, bb_property, require_cycles};
use serde_json::json;
use std::collections::BTreeSet;
use tear_pbt::prelude::*;

// ---------------------------------------------------------------------------
// Shared constant Blood scripts (one compile per script hash, reused by args)
// ---------------------------------------------------------------------------

const SCRIPT_TEX_CHECKER_GRAD: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let kind = baku.arg_str("kind", "checker")
    let scale = baku.arg_f32("scale", 2.0)
    let g = s.graph("ProcTex")?
    let tc = g.tex_coord()?
    let tex = if kind == "checker" {
        g.node("checker_texture")?.float("scale", scale)?.vec("color1", [1.0, 1.0, 1.0])?.vec("color2", [0.0, 0.0, 0.0])?.input("vector", tc, "object")?
    } else {
        g.node("gradient_texture")?.text("gradient_type", "linear")?.input("vector", tc, "object")?
    }
    let em = g.emission([1.0, 1.0, 1.0], 1.0)?.input("color", tex, "color")?
    let _ = g.surface(em, "Emission")?
    let _ = s.mesh("Plane", [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?.mat(g.mat)?
    s.sky(0.0, 0.0, 0.0)?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.5, 0.5, 1.3).look_at(0.5, 0.5, 0.0) })?
    s.frame(0u32)?
}
"#;

const SCRIPT_TEX_WAVE_BRICK: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let kind = baku.arg_str("kind", "wave")
    let scale = baku.arg_f32("scale", 2.0)
    let profile = baku.arg_str("profile", "sine")
    let wave_type = baku.arg_str("wave_type", "bands")
    let g = s.graph("ProcTex")?
    let tc = g.tex_coord()?
    let tex = if kind == "wave" {
        g.node("wave_texture")?.float("scale", scale)?.text("wave_type", wave_type)?.text("bands_direction", "x")?.text("rings_direction", "x")?.text("profile", profile)?.input("vector", tc, "object")?
    } else {
        g.node("brick_texture")?.float("scale", scale)?.float("mortar_size", 0.03)?.float("mortar_smooth", 0.0)?.float("brick_width", 0.5)?.float("row_height", 0.25)?.vec("color1", [1.0, 0.0, 0.0])?.vec("color2", [1.0, 1.0, 0.0])?.vec("mortar", [0.0, 0.0, 1.0])?.input("vector", tc, "object")?
    }
    let em = g.emission([1.0, 1.0, 1.0], 1.0)?.input("color", tex, "color")?
    let _ = g.surface(em, "Emission")?
    let _ = s.mesh("Plane", [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?.mat(g.mat)?
    s.sky(0.0, 0.0, 0.0)?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.5, 0.5, 1.3).look_at(0.5, 0.5, 0.0) })?
    s.frame(0u32)?
}
"#;

const SCRIPT_TEX_NOISE_VORONOI: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let kind = baku.arg_str("kind", "noise")
    let scale = baku.arg_f32("scale", 8.0)
    let detail = baku.arg_f32("detail", 4.0)
    let feature = baku.arg_str("feature", "f1")
    let metric = baku.arg_str("metric", "euclidean")
    let ntype = baku.arg_str("ntype", "fBM")
    let norm = baku.arg_str("norm", "1")
    let g = s.graph("ProcTex")?
    let tc = g.tex_coord()?
    let em = if kind == "noise" {
        let n = g.node("noise_texture")?.float("scale", scale)?.float("detail", detail)?.float("roughness", 0.5)?.flag("use_normalize", true)?.text("type", ntype)?.input("vector", tc, "object")?
        g.emission([1.0, 1.0, 1.0], 1.0)?.input("color", n, "color")?
    } else {
        let v = g.node("voronoi_texture")?.float("scale", scale)?.text("feature", feature)?.text("metric", metric)?.flag("use_normalize", norm == "1")?.input("vector", tc, "object")?
        g.emission([1.0, 1.0, 1.0], 1.0)?.input("color", v, "distance")?
    }
    let _ = g.surface(em, "Emission")?
    let _ = s.mesh("Plane", [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?.mat(g.mat)?
    s.sky(0.0, 0.0, 0.0)?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.5, 0.5, 1.3).look_at(0.5, 0.5, 0.0) })?
    s.frame(0u32)?
}
"#;

const SCRIPT_TEX_EXTRA: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let kind = baku.arg_str("kind", "white")
    let dims = baku.arg_str("dims", "3D")
    let depth = baku.arg_i32("depth", 2i32)
    let scale = baku.arg_f32("scale", 4.0)
    let outlet = baku.arg_str("outlet", "value")
    let g = s.graph("ProcTex")?
    let tc = g.tex_coord()?
    let em = if kind == "white" {
        let m = g.mapping([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [8.0, 8.0, 8.0])?.input("vector", tc, "object")?
        let w = if dims == "1D" {
            let sep = g.node("separate_xyz")?.input("vector", m, "vector")?
            let scaled = g.math("MULTIPLY")?.input("value1", sep, "x")?.float("value2", 0.8)?
            let shifted = g.math("ADD")?.input("value1", scaled, "value")?.float("value2", 0.1752)?
            let cell = g.math("FLOOR")?.input("value1", shifted, "value")?
            g.node("white_noise_texture")?.text("dimensions", dims)?.input("w", cell, "value")?
        } else {
            g.node("white_noise_texture")?.text("dimensions", dims)?.input("vector", m, "vector")?
        }
        g.emission([1.0, 1.0, 1.0], 1.0)?.input("color", w, "value")?
    } else if kind == "magic" {
        let mg = g.node("magic_texture")?.float("scale", scale)?.float("distortion", 1.0)?.int("depth", depth)?.input("vector", tc, "object")?
        g.emission([1.0, 1.0, 1.0], 1.0)?.input("color", mg, "color")?
    } else {
        let gb = g.node("gabor_texture")?.float("scale", scale)?.float("frequency", 2.0)?.input("vector", tc, "object")?
        g.emission([1.0, 1.0, 1.0], 1.0)?.input("color", gb, outlet)?
    }
    let _ = g.surface(em, "Emission")?
    let _ = s.mesh("Plane", [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?.mat(g.mat)?
    s.sky(0.0, 0.0, 0.0)?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.5, 0.5, 1.3).look_at(0.5, 0.5, 0.0) })?
    s.frame(0u32)?
}
"#;

const SCRIPT_TEX_PROP: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let kind = baku.arg_str("kind", "checker")
    let scale = baku.arg_f32("scale", 2.0)
    let profile = baku.arg_str("profile", "sine")
    let feature = baku.arg_str("feature", "f1")
    let g = s.graph("ProcTex")?
    let tc = g.tex_coord()?
    let em = if kind == "checker" {
        let c = g.node("checker_texture")?.float("scale", scale)?.vec("color1", [1.0, 1.0, 1.0])?.vec("color2", [0.0, 0.0, 0.0])?.input("vector", tc, "object")?
        g.emission([1.0, 1.0, 1.0], 1.0)?.input("color", c, "color")?
    } else if kind == "wave" {
        let w = g.node("wave_texture")?.float("scale", scale)?.text("wave_type", "bands")?.text("bands_direction", "x")?.text("profile", profile)?.input("vector", tc, "object")?
        g.emission([1.0, 1.0, 1.0], 1.0)?.input("color", w, "color")?
    } else if kind == "noise" {
        let n = g.node("noise_texture")?.float("scale", scale)?.float("detail", 2.0)?.float("roughness", 0.5)?.flag("use_normalize", true)?.text("type", "fBM")?.input("vector", tc, "object")?
        g.emission([1.0, 1.0, 1.0], 1.0)?.input("color", n, "color")?
    } else {
        let v = g.node("voronoi_texture")?.float("scale", scale)?.text("feature", feature)?.text("metric", "euclidean")?.flag("use_normalize", true)?.input("vector", tc, "object")?
        g.emission([1.0, 1.0, 1.0], 1.0)?.input("color", v, "distance")?
    }
    let _ = g.surface(em, "Emission")?
    let _ = s.mesh("Plane", [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?.mat(g.mat)?
    s.sky(0.0, 0.0, 0.0)?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.5, 0.5, 1.3).look_at(0.5, 0.5, 0.0) })?
    s.frame(0u32)?
}
"#;

const SCRIPT_ALL_ENUMS: &str = r#"use baku;

priv fn say(line: str) needs { std.sys.Stdio } {
    std.sys.Stdio.write_out(std.bytes.of_str("${line}\n")) ?? ()
}

pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let g = s.graph("AllProcedural")?
    let tc = g.tex_coord()?
    let _ = g.node("noise_texture")?.text("type", "fBM")?.input("vector", tc, "object")?
    let _ = g.node("noise_texture")?.text("type", "multifractal")?.input("vector", tc, "object")?
    let _ = g.node("noise_texture")?.text("type", "ridged_multifractal")?.input("vector", tc, "object")?
    let _ = g.node("noise_texture")?.text("type", "hetero_terrain")?.input("vector", tc, "object")?
    let _ = g.node("noise_texture")?.text("type", "hybrid_multifractal")?.input("vector", tc, "object")?
    let _ = g.node("voronoi_texture")?.text("feature", "f1")?.text("metric", "euclidean")?.input("vector", tc, "object")?
    let _ = g.node("voronoi_texture")?.text("feature", "f2")?.text("metric", "manhattan")?.input("vector", tc, "object")?
    let _ = g.node("voronoi_texture")?.text("feature", "smooth_f1")?.text("metric", "chebychev")?.input("vector", tc, "object")?
    let _ = g.node("voronoi_texture")?.text("feature", "distance_to_edge")?.text("metric", "minkowski")?.input("vector", tc, "object")?
    let _ = g.node("voronoi_texture")?.text("feature", "n_sphere_radius")?.input("vector", tc, "object")?
    let _ = g.node("wave_texture")?.text("wave_type", "bands")?.text("bands_direction", "x")?.text("profile", "sine")?.input("vector", tc, "object")?
    let _ = g.node("wave_texture")?.text("wave_type", "bands")?.text("bands_direction", "y")?.text("profile", "saw")?.input("vector", tc, "object")?
    let _ = g.node("wave_texture")?.text("wave_type", "bands")?.text("bands_direction", "z")?.text("profile", "tri")?.input("vector", tc, "object")?
    let _ = g.node("wave_texture")?.text("wave_type", "bands")?.text("bands_direction", "diagonal")?.input("vector", tc, "object")?
    let _ = g.node("wave_texture")?.text("wave_type", "rings")?.text("rings_direction", "x")?.input("vector", tc, "object")?
    let _ = g.node("wave_texture")?.text("wave_type", "rings")?.text("rings_direction", "y")?.input("vector", tc, "object")?
    let _ = g.node("wave_texture")?.text("wave_type", "rings")?.text("rings_direction", "z")?.input("vector", tc, "object")?
    let _ = g.node("wave_texture")?.text("wave_type", "rings")?.text("rings_direction", "spherical")?.input("vector", tc, "object")?
    let _ = g.node("gradient_texture")?.text("gradient_type", "linear")?.input("vector", tc, "object")?
    let _ = g.node("gradient_texture")?.text("gradient_type", "quadratic")?.input("vector", tc, "object")?
    let _ = g.node("gradient_texture")?.text("gradient_type", "easing")?.input("vector", tc, "object")?
    let _ = g.node("gradient_texture")?.text("gradient_type", "diagonal")?.input("vector", tc, "object")?
    let _ = g.node("gradient_texture")?.text("gradient_type", "radial")?.input("vector", tc, "object")?
    let _ = g.node("gradient_texture")?.text("gradient_type", "quadratic_sphere")?.input("vector", tc, "object")?
    let _ = g.node("gradient_texture")?.text("gradient_type", "spherical")?.input("vector", tc, "object")?
    let _ = g.node("brick_texture")?.float("offset", 0.5)?.float("squash", 1.0)?.int("offset_frequency", 2i32)?.int("squash_frequency", 2i32)?.input("vector", tc, "object")?
    let _ = g.node("white_noise_texture")?.text("dimensions", "1D")?.input("vector", tc, "object")?
    let _ = g.node("white_noise_texture")?.text("dimensions", "2D")?.input("vector", tc, "object")?
    let _ = g.node("white_noise_texture")?.text("dimensions", "3D")?.input("vector", tc, "object")?
    let _ = g.node("white_noise_texture")?.text("dimensions", "4D")?.input("vector", tc, "object")?
    let _ = g.node("magic_texture")?.int("depth", 1i32)?.float("distortion", 0.5)?.float("scale", 4.0)?.input("vector", tc, "object")?
    let _ = g.node("gabor_texture")?.float("scale", 4.0)?.float("frequency", 2.0)?.input("vector", tc, "object")?
    let checker = g.node("checker_texture")?.float("scale", 2.5)?.vec("color1", [1.0, 1.0, 1.0])?.vec("color2", [0.0, 0.0, 0.0])?.input("vector", tc, "object")?
    let em = g.emission([1.0, 1.0, 1.0], 1.0)?.input("color", checker, "color")?
    let _ = g.surface(em, "Emission")?
    let _ = s.mesh("Plane", [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?.mat(g.mat)?
    s.sky(0.0, 0.0, 0.0)?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.5, 0.5, 1.3).look_at(0.5, 0.5, 0.0) })?
    s.frame(0u32)?
    say("VALID")
}
"#;

const SCRIPT_REOPEN_OBSERVE: &str = r#"use baku;

priv fn say(line: str) needs { std.sys.Stdio } {
    std.sys.Stdio.write_out(std.bytes.of_str("${line}\n")) ?? ()
}

pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let m = s.find_material("AllProcedural")?
    let _ = m
    say("REOPEN_OK")
}
"#;

const SCRIPT_BAD_NODE: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let g = s.graph("BadNode")?
    let _ = g.node("no_such_texture")?
}
"#;

const SCRIPT_BAD_ENUM: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let g = s.graph("BadEnum")?
    let _ = g.node("voronoi_texture")?.text("feature", "bogus")?
}
"#;

// ---------------------------------------------------------------------------
// EXR analysis helpers
// ---------------------------------------------------------------------------

fn exr_r(info: &ExrInfo) -> &[f32] {
    &exr_channel(info, "R").samples
}

fn r_bounds(info: &ExrInfo) -> (f64, f64) {
    let ch = exr_channel(info, "R");
    (f64::from(ch.min), f64::from(ch.max))
}

fn max_abs_diff_rgb(a: &ExrInfo, b: &ExrInfo) -> f64 {
    let mut worst = 0.0_f64;
    for leaf in ["R", "G", "B"] {
        for (x, y) in exr_channel(a, leaf)
            .samples
            .iter()
            .zip(exr_channel(b, leaf).samples.iter())
        {
            worst = worst.max((f64::from(*x) - f64::from(*y)).abs());
        }
    }
    worst
}

fn mean_abs_diff_r(a: &ExrInfo, b: &ExrInfo) -> f64 {
    let sa = exr_r(a);
    let sb = exr_r(b);
    let sum: f64 = sa
        .iter()
        .zip(sb.iter())
        .map(|(&x, &y)| (f64::from(x) - f64::from(y)).abs())
        .sum();
    sum / sa.len().max(1) as f64
}

fn mean_neighbor_grad_r(info: &ExrInfo) -> f64 {
    let w = info.width;
    let s = exr_r(info);
    let mut sum = 0.0_f64;
    let mut n = 0usize;
    for row in s.chunks_exact(w) {
        for pair in row.windows(2) {
            sum += (f64::from(pair[1]) - f64::from(pair[0])).abs();
            n += 1;
        }
    }
    for y in 0..info.height.saturating_sub(1) {
        let a = &s[y * w..(y + 1) * w];
        let b = &s[(y + 1) * w..(y + 2) * w];
        for (pa, pb) in a.iter().zip(b.iter()) {
            sum += (f64::from(*pb) - f64::from(*pa)).abs();
            n += 1;
        }
    }
    sum / n.max(1) as f64
}

fn row_runs(info: &ExrInfo, y: usize, threshold: f64, margin: usize) -> usize {
    let w = info.width;
    let row = &exr_r(info)[y * w..(y + 1) * w];
    let seg = &row[margin..row.len() - margin];
    let mut runs = 1usize;
    for pair in seg.windows(2) {
        if (f64::from(pair[0]) > threshold) != (f64::from(pair[1]) > threshold) {
            runs += 1;
        }
    }
    runs
}

fn col_values(info: &ExrInfo, x: usize) -> Vec<f64> {
    exr_r(info)
        .chunks_exact(info.width)
        .map(|row| f64::from(row[x]))
        .collect()
}

fn col_runs(info: &ExrInfo, x: usize, threshold: f64, margin: usize) -> usize {
    let col = col_values(info, x);
    let seg = &col[margin..col.len() - margin];
    let mut runs = 1usize;
    for pair in seg.windows(2) {
        if (pair[0] > threshold) != (pair[1] > threshold) {
            runs += 1;
        }
    }
    runs
}

fn row_mid_crossings(info: &ExrInfo, y: usize, level: f64) -> usize {
    let w = info.width;
    let row = &exr_r(info)[y * w..(y + 1) * w];
    row.windows(2)
        .filter(|p| {
            let a = f64::from(p[0]) - level;
            let b = f64::from(p[1]) - level;
            (a < 0.0 && b >= 0.0) || (a >= 0.0 && b < 0.0)
        })
        .count()
}

fn col_mid_crossings(info: &ExrInfo, x: usize, level: f64) -> usize {
    let col = col_values(info, x);
    col.windows(2)
        .filter(|p| {
            let a = p[0] - level;
            let b = p[1] - level;
            (a < 0.0 && b >= 0.0) || (a >= 0.0 && b < 0.0)
        })
        .count()
}

fn values_spread(values: &[f64]) -> f64 {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in values {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    if lo.is_finite() && hi.is_finite() {
        hi - lo
    } else {
        0.0
    }
}

fn row_step_stats(info: &ExrInfo, y: usize) -> (usize, usize, usize, f64) {
    let w = info.width;
    let row = &exr_r(info)[y * w..(y + 1) * w];
    let mut pos = 0usize;
    let mut neg = 0usize;
    let mut total = 0usize;
    let mut max_abs = 0.0_f64;
    for pair in row.windows(2) {
        let d = f64::from(pair[1]) - f64::from(pair[0]);
        total += 1;
        if d > 1e-4 {
            pos += 1;
        }
        if d < -1e-4 {
            neg += 1;
        }
        max_abs = max_abs.max(d.abs());
    }
    (pos, neg, total, max_abs)
}

fn total_transitions_r(info: &ExrInfo, thresh: f64) -> usize {
    let w = info.width;
    let s = exr_r(info);
    let mut count = 0usize;
    for row in s.chunks_exact(w) {
        count += row
            .windows(2)
            .filter(|p| (f64::from(p[1]) - f64::from(p[0])).abs() > thresh)
            .count();
    }
    let rows: Vec<&[f32]> = s.chunks_exact(w).collect();
    for pair in rows.windows(2) {
        for (a, b) in pair[0].iter().zip(pair[1].iter()) {
            if (f64::from(*b) - f64::from(*a)).abs() > thresh {
                count += 1;
            }
        }
    }
    count
}

fn distinct_quantized(info: &ExrInfo, scale: f64) -> usize {
    let mut set = BTreeSet::new();
    for &v in exr_r(info) {
        set.insert((f64::from(v) * scale).round() as i64);
    }
    set.len()
}

fn two_tone_fractions(info: &ExrInfo) -> (f64, f64) {
    let s = exr_r(info);
    let low = s.iter().filter(|&&v| v < 0.05).count();
    let high = s.iter().filter(|&&v| v > 0.95).count();
    let total = s.len().max(1) as f64;
    (low as f64 / total, high as f64 / total)
}

fn max_rgb_spread(info: &ExrInfo) -> f64 {
    let r = &exr_channel(info, "R").samples;
    let g = &exr_channel(info, "G").samples;
    let b = &exr_channel(info, "B").samples;
    let mut worst = 0.0_f64;
    for ((&rv, &gv), &bv) in r.iter().zip(g.iter()).zip(b.iter()) {
        let rv = f64::from(rv);
        worst = worst.max((rv - f64::from(gv)).abs());
        worst = worst.max((rv - f64::from(bv)).abs());
    }
    worst
}

fn brick_class_fractions(info: &ExrInfo) -> (f64, f64, f64, f64) {
    // Cycles brick: mortar = mortar color; brick = mix(color1, color2, tint)
    // where tint is a per-brick pseudo-random value biased by "bias". With
    // color1=(1,0,0), color2=(1,1,0), mortar=(0,0,1), brick pixels have R~1,
    // B~0 and G is the continuous per-brick tint in [0, 1].
    let r = &exr_channel(info, "R").samples;
    let g = &exr_channel(info, "G").samples;
    let b = &exr_channel(info, "B").samples;
    let mut mortar = 0usize;
    let mut brick = 0usize;
    let mut tint_min = f64::INFINITY;
    let mut tint_max = f64::NEG_INFINITY;
    for ((&rv, &gv), &bv) in r.iter().zip(g.iter()).zip(b.iter()) {
        let rv = f64::from(rv);
        let gv = f64::from(gv);
        let bv = f64::from(bv);
        if rv < 0.1 && bv > 0.9 {
            mortar += 1;
        } else if rv > 0.9 && bv < 0.1 {
            brick += 1;
            tint_min = tint_min.min(gv);
            tint_max = tint_max.max(gv);
        }
    }
    let total = r.len().max(1) as f64;
    (
        mortar as f64 / total,
        brick as f64 / total,
        tint_min,
        tint_max,
    )
}

// ---------------------------------------------------------------------------
// P-BB-09D-S02-1: Checker alternation/frequency doubling and gradient ramp
// ---------------------------------------------------------------------------

#[test]
fn t09d_s02_checker_and_gradient_exr() {
    let prop = "P-BB-09D-S02-1";
    let Some(_w) = require_cycles(prop) else {
        return;
    };
    let sb = Sandbox::new("t09-s02-1").expect("sandbox");

    let args_c2 = [arg_s("kind", "checker"), arg_f("scale", 2.0)];
    run_blood(&sb, "s", SCRIPT_TEX_CHECKER_GRAD, true, &args_c2, prop);
    let (_r, c2) = render_cycles_exr(&sb, "s", "checker2.exr", 0, 32, 32, 1, prop);
    let args_c4 = [arg_s("kind", "checker"), arg_f("scale", 4.0)];
    run_blood(&sb, "s", SCRIPT_TEX_CHECKER_GRAD, true, &args_c4, prop);
    let (_r, c4) = render_cycles_exr(&sb, "s", "checker4.exr", 0, 32, 32, 1, prop);
    let args_g = [arg_s("kind", "gradient"), arg_f("scale", 1.0)];
    run_blood(&sb, "s", SCRIPT_TEX_CHECKER_GRAD, true, &args_g, prop);
    let (_r, grad) = render_cycles_exr(&sb, "s", "gradient.exr", 0, 32, 32, 1, prop);

    for (label, info, want_runs) in [("checker2", &c2, 2usize), ("checker4", &c4, 4usize)] {
        assert_eq!((info.width, info.height), (32, 32), "{prop}: {label}: size");
        let (low, high) = two_tone_fractions(info);
        assert!(
            (0.38..=0.62).contains(&low) && (0.38..=0.62).contains(&high),
            "{prop}: {label}: two-tone fractions low={low} high={high}"
        );
        assert!(
            low + high >= 0.98,
            "{prop}: {label}: not strictly two-tone, low+high={}",
            low + high
        );
        assert!(
            max_rgb_spread(info) <= 0.02,
            "{prop}: {label}: checker must be grayscale, spread {}",
            max_rgb_spread(info)
        );
        let rr = row_runs(info, 16, 0.5, 2);
        let cr = col_runs(info, 16, 0.5, 2);
        assert_eq!(
            rr, want_runs,
            "{prop}: {label}: horizontal cell runs {rr} != {want_runs}"
        );
        assert_eq!(
            cr, want_runs,
            "{prop}: {label}: vertical cell runs {cr} != {want_runs}"
        );
    }

    let (lo, hi) = r_bounds(&grad);
    assert!(lo < 0.08, "{prop}: gradient min {lo} too high");
    assert!(hi > 0.92, "{prop}: gradient max {hi} too low");
    let mean = exr_rgb_mean(&grad)[0];
    assert!(
        (0.40..=0.60).contains(&mean),
        "{prop}: gradient mean {mean} not near 0.5"
    );
    assert!(
        exr_rgb_stddev(&grad)[0] > 0.2,
        "{prop}: gradient spatial stddev too low"
    );
    assert!(
        max_rgb_spread(&grad) <= 0.02,
        "{prop}: linear gradient must be grayscale, spread {}",
        max_rgb_spread(&grad)
    );
    let col_spread = values_spread(&col_values(&grad, 16));
    assert!(
        col_spread <= 0.02,
        "{prop}: linear x gradient must be constant along y, spread {col_spread}"
    );

    let rows: Vec<&[f32; 32]> = exr_r(&grad).as_chunks::<32>().0.iter().collect();
    let mut first_rising: Option<bool> = None;
    for (ri, row) in rows.iter().enumerate() {
        let rising = f64::from(row[row.len() - 1]) > f64::from(row[0]);
        match first_rising {
            None => first_rising = Some(rising),
            Some(want) => assert_eq!(
                rising, want,
                "{prop}: gradient row {ri} flips monotonic direction"
            ),
        }
        let mut along = 0usize;
        let total = row.len() - 1;
        for pair in row.windows(2) {
            let d = f64::from(pair[1]) - f64::from(pair[0]);
            if rising {
                assert!(d >= -0.01, "{prop}: gradient row {ri} reverses: d={d}");
                if d > 1e-4 {
                    along += 1;
                }
            } else {
                assert!(d <= 0.01, "{prop}: gradient row {ri} reverses: d={d}");
                if d < -1e-4 {
                    along += 1;
                }
            }
        }
        assert!(
            along as f64 >= 0.85 * total as f64,
            "{prop}: gradient row {ri} not monotone: {along}/{total} steps along direction"
        );
        let span = (f64::from(row[row.len() - 1]) - f64::from(row[0])).abs();
        assert!(span > 0.8, "{prop}: gradient row {ri} span {span} too small");
    }
}

// ---------------------------------------------------------------------------
// P-BB-09D-S02-2: Wave periodicity/profiles/rings and brick two-tone EXR
// ---------------------------------------------------------------------------

#[test]
fn t09d_s02_wave_and_brick_exr() {
    let prop = "P-BB-09D-S02-2";
    let Some(_w) = require_cycles(prop) else {
        return;
    };
    let sb = Sandbox::new("t09-s02-2").expect("sandbox");

    let wave_args = |scale: f64, profile: &str, wave_type: &str| {
        [
            arg_s("kind", "wave"),
            arg_f("scale", scale),
            arg_s("profile", profile),
            arg_s("wave_type", wave_type),
        ]
    };

    run_blood(
        &sb,
        "s",
        SCRIPT_TEX_WAVE_BRICK,
        true,
        &wave_args(2.0, "sine", "bands"),
        prop,
    );
    let (_r, sine2) = render_cycles_exr(&sb, "s", "sine2.exr", 0, 32, 32, 1, prop);
    run_blood(
        &sb,
        "s",
        SCRIPT_TEX_WAVE_BRICK,
        true,
        &wave_args(4.0, "sine", "bands"),
        prop,
    );
    let (_r, sine4) = render_cycles_exr(&sb, "s", "sine4.exr", 0, 32, 32, 1, prop);
    run_blood(
        &sb,
        "s",
        SCRIPT_TEX_WAVE_BRICK,
        true,
        &wave_args(2.0, "sine", "rings"),
        prop,
    );
    let (_r, rings2) = render_cycles_exr(&sb, "s", "rings2.exr", 0, 32, 32, 1, prop);
    run_blood(
        &sb,
        "s",
        SCRIPT_TEX_WAVE_BRICK,
        true,
        &wave_args(2.0, "saw", "bands"),
        prop,
    );
    let (_r, saw2) = render_cycles_exr(&sb, "s", "saw2.exr", 0, 32, 32, 1, prop);
    run_blood(
        &sb,
        "s",
        SCRIPT_TEX_WAVE_BRICK,
        true,
        &wave_args(2.0, "tri", "bands"),
        prop,
    );
    let (_r, tri2) = render_cycles_exr(&sb, "s", "tri2.exr", 0, 32, 32, 1, prop);

    for (label, info) in [
        ("sine2", &sine2),
        ("sine4", &sine4),
        ("rings2", &rings2),
        ("saw2", &saw2),
        ("tri2", &tri2),
    ] {
        let (lo, hi) = r_bounds(info);
        assert!(
            lo >= -0.05 && hi <= 1.05,
            "{prop}: {label}: wave bounds {lo}..{hi}"
        );
        assert!(
            exr_rgb_stddev(info)[0] > 0.1,
            "{prop}: {label}: wave stddev too low"
        );
        assert!(
            max_rgb_spread(info) <= 0.02,
            "{prop}: {label}: wave output not grayscale"
        );
    }

    let c2 = row_mid_crossings(&sine2, 16, 0.5);
    let c4 = row_mid_crossings(&sine4, 16, 0.5);
    // Cycles evaluates sin(x * scale * 20.0), so scale 2 over the visible plane
    // width gives ~6 cycles (~11-12 crossings on a 32 px row), and scale 4 doubles it.
    assert!(
        (8..=16).contains(&c2),
        "{prop}: sine scale 2 crossings {c2} not in [8,16]"
    );
    assert!(
        (16..=30).contains(&c4),
        "{prop}: sine scale 4 crossings {c4} not in [16,30]"
    );
    let ratio = c4 as f64 / c2 as f64;
    assert!(
        (1.5..=3.0).contains(&ratio),
        "{prop}: wave frequency ratio {ratio} (c2={c2}, c4={c4})"
    );
    assert!(
        c4 >= c2 + 2,
        "{prop}: scale 2 -> 4 crossings did not double: {c2} -> {c4}"
    );

    // Bands x depends only on x (constant along columns / y); rings around X depend only on y.
    assert!(
        values_spread(&col_values(&sine2, 16)) <= 0.01,
        "{prop}: bands x must be constant along y"
    );
    assert!(
        values_spread(&col_values(&sine4, 16)) <= 0.01,
        "{prop}: bands x scale 4 must be constant along y"
    );
    let ring_span_row: Vec<f64> = exr_r(&rings2)[16 * 32..17 * 32]
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    assert!(
        values_spread(&ring_span_row) <= 0.01,
        "{prop}: rings around X must be constant along x"
    );
    let ring_cross = col_mid_crossings(&rings2, 16, 0.5);
    assert!(
        (8..=16).contains(&ring_cross),
        "{prop}: rings scale 2 vertical crossings {ring_cross} not in [8,16]"
    );

    let (spos, sneg, stotal, smax) = row_step_stats(&saw2, 16);
    let dominant = spos.max(sneg) as f64 / stotal.max(1) as f64;
    assert!(
        smax > 0.4,
        "{prop}: saw profile lacks a sharp wrap drop, max step {smax}"
    );
    assert!(
        dominant > 0.75,
        "{prop}: saw profile not dominated by its ramp: {dominant}"
    );
    let (tpos, tneg, ttotal, tmax) = row_step_stats(&tri2, 16);
    let tri_pos = tpos as f64 / ttotal.max(1) as f64;
    let tri_neg = tneg as f64 / ttotal.max(1) as f64;
    assert!(
        tmax < 0.5,
        "{prop}: tri profile should not have a sharp jump, max step {tmax}"
    );
    assert!(
        (0.25..=0.75).contains(&tri_pos) && (0.25..=0.75).contains(&tri_neg),
        "{prop}: tri profile should rise and fall evenly: pos={tri_pos} neg={tri_neg}"
    );

    let brick_args = |scale: f64| [arg_s("kind", "brick"), arg_f("scale", scale)];
    run_blood(&sb, "s", SCRIPT_TEX_WAVE_BRICK, true, &brick_args(1.0), prop);
    let (_r, b1) = render_cycles_exr(&sb, "s", "brick1.exr", 0, 32, 32, 1, prop);
    run_blood(&sb, "s", SCRIPT_TEX_WAVE_BRICK, true, &brick_args(2.0), prop);
    let (_r, b2) = render_cycles_exr(&sb, "s", "brick2.exr", 0, 32, 32, 1, prop);

    for (label, info) in [("brick1", &b1), ("brick2", &b2)] {
        let (mortar, brick, tint_min, tint_max) = brick_class_fractions(info);
        assert!(
            (0.05..=0.70).contains(&mortar),
            "{prop}: {label}: mortar fraction {mortar}"
        );
        assert!(brick > 0.20, "{prop}: {label}: brick fraction {brick}");
        assert!(
            mortar + brick >= 0.95,
            "{prop}: {label}: brick+mortar classified fraction {} too low",
            mortar + brick
        );
        // Cycles blends color1 -> color2 per brick with a continuous tint;
        // the bias=0 hash spans a broad range across bricks.
        assert!(
            tint_min < 0.5 && tint_max > 0.5 && tint_max - tint_min > 0.2,
            "{prop}: {label}: brick tint range {tint_min}..{tint_max} lacks color1/color2 blend"
        );
        assert!(
            exr_rgb_stddev(info)[0] > 0.2,
            "{prop}: {label}: brick stddev too low"
        );
    }
    let tr1 = total_transitions_r(&b1, 0.5);
    let tr2 = total_transitions_r(&b2, 0.5);
    assert!(tr1 > 20, "{prop}: brick scale 1 transitions {tr1} too low");
    assert!(
        tr2 as f64 >= 1.3 * tr1 as f64,
        "{prop}: brick scale doubling did not increase transitions: {tr1} -> {tr2}"
    );
}

// ---------------------------------------------------------------------------
// P-BB-09D-S02-3: Noise and Voronoi statistics + scale gradients
// ---------------------------------------------------------------------------

#[test]
fn t09d_s02_noise_and_voronoi_exr() {
    let prop = "P-BB-09D-S02-3";
    let Some(_w) = require_cycles(prop) else {
        return;
    };
    let sb = Sandbox::new("t09-s02-3").expect("sandbox");

    let noise_args = |scale: f64, detail: f64| {
        [
            arg_s("kind", "noise"),
            arg_f("scale", scale),
            arg_f("detail", detail),
            arg_s("ntype", "fBM"),
        ]
    };
    run_blood(
        &sb,
        "s",
        SCRIPT_TEX_NOISE_VORONOI,
        true,
        &noise_args(8.0, 4.0),
        prop,
    );
    let (_r, n8) = render_cycles_exr(&sb, "s", "noise8.exr", 0, 32, 32, 1, prop);
    let (_r, n8b) = render_cycles_exr(&sb, "s", "noise8b.exr", 0, 32, 32, 1, prop);
    let det = max_abs_diff_rgb(&n8, &n8b);
    assert!(
        det <= 1e-5,
        "{prop}: noise repeat render differs by {det}"
    );

    let (lo, hi) = r_bounds(&n8);
    assert!(
        lo >= -0.02 && hi <= 1.02,
        "{prop}: normalized noise bounds {lo}..{hi}"
    );
    let mean = exr_rgb_mean(&n8)[0];
    assert!(
        (0.10..=0.90).contains(&mean),
        "{prop}: noise mean {mean}"
    );
    let std8 = exr_rgb_stddev(&n8)[0];
    assert!(std8 > 0.04, "{prop}: noise spatial stddev {std8}");
    let distinct = distinct_quantized(&n8, 1000.0);
    assert!(distinct >= 10, "{prop}: noise distinct values {distinct}");

    run_blood(
        &sb,
        "s",
        SCRIPT_TEX_NOISE_VORONOI,
        true,
        &noise_args(16.0, 4.0),
        prop,
    );
    let (_r, n16) = render_cycles_exr(&sb, "s", "noise16.exr", 0, 32, 32, 1, prop);
    run_blood(
        &sb,
        "s",
        SCRIPT_TEX_NOISE_VORONOI,
        true,
        &noise_args(8.0, 0.0),
        prop,
    );
    let (_r, n8d0) = render_cycles_exr(&sb, "s", "noise8d0.exr", 0, 32, 32, 1, prop);

    let g8 = mean_neighbor_grad_r(&n8);
    let g16 = mean_neighbor_grad_r(&n16);
    assert!(
        g8 > 0.005 && g16 >= 1.1 * g8 && g16 <= 4.0 * g8,
        "{prop}: noise scale gradient did not increase: scale8={g8} scale16={g16}"
    );
    let detail_diff = mean_abs_diff_r(&n8, &n8d0);
    assert!(
        detail_diff > 0.005,
        "{prop}: detail 4 vs 0 renders too similar: mean diff {detail_diff}"
    );

    let vor_args = |scale: f64, feature: &str| {
        [
            arg_s("kind", "voronoi"),
            arg_f("scale", scale),
            arg_s("feature", feature),
            arg_s("metric", "euclidean"),
        ]
    };
    run_blood(
        &sb,
        "s",
        SCRIPT_TEX_NOISE_VORONOI,
        true,
        &vor_args(6.0, "f1"),
        prop,
    );
    let (_r, v6f1) = render_cycles_exr(&sb, "s", "vor6f1.exr", 0, 32, 32, 1, prop);
    run_blood(
        &sb,
        "s",
        SCRIPT_TEX_NOISE_VORONOI,
        true,
        &vor_args(12.0, "f1"),
        prop,
    );
    let (_r, v12f1) = render_cycles_exr(&sb, "s", "vor12f1.exr", 0, 32, 32, 1, prop);
    run_blood(
        &sb,
        "s",
        SCRIPT_TEX_NOISE_VORONOI,
        true,
        &vor_args(6.0, "f2"),
        prop,
    );
    let (_r, v6f2) = render_cycles_exr(&sb, "s", "vor6f2.exr", 0, 32, 32, 1, prop);
    run_blood(
        &sb,
        "s",
        SCRIPT_TEX_NOISE_VORONOI,
        true,
        &vor_args(6.0, "distance_to_edge"),
        prop,
    );
    let (_r, v6edge) = render_cycles_exr(&sb, "s", "vor6edge.exr", 0, 32, 32, 1, prop);

    for (label, info) in [
        ("vor6f1", &v6f1),
        ("vor12f1", &v12f1),
        ("vor6f2", &v6f2),
        ("vor6edge", &v6edge),
    ] {
        let (lo_v, hi_v) = r_bounds(info);
        assert!(
            lo_v >= -0.01 && hi_v <= 5.0,
            "{prop}: {label}: voronoi bounds {lo_v}..{hi_v}"
        );
    }
    let (lo1, hi1) = r_bounds(&v6f1);
    assert!(lo1 < 0.15, "{prop}: vor f1 min {lo1} not near 0");
    assert!(hi1 > 0.10, "{prop}: vor f1 max {hi1} too small");
    assert!(
        exr_rgb_stddev(&v6f1)[0] > 0.02,
        "{prop}: vor f1 spatial stddev too low"
    );
    let edge_std = exr_rgb_stddev(&v6edge)[0];
    assert!(
        edge_std > 0.01,
        "{prop}: voronoi distance_to_edge stddev {edge_std}"
    );
    assert!(
        distinct_quantized(&v6edge, 1000.0) >= 3,
        "{prop}: voronoi distance_to_edge lacks distinct values"
    );

    let vg6 = mean_neighbor_grad_r(&v6f1);
    let vg12 = mean_neighbor_grad_r(&v12f1);
    assert!(
        vg12 >= 1.2 * vg6,
        "{prop}: voronoi scale 12 gradient {vg12} not > 1.2x scale 6 {vg6}"
    );
    let f1f2_diff = mean_abs_diff_r(&v6f1, &v6f2);
    assert!(
        f1f2_diff > 0.002,
        "{prop}: voronoi f1 and f2 outputs too similar: {f1f2_diff}"
    );
    // Cycles Normalize applies different feature-specific scales to F1 and F2,
    // so their normalized means are not ordered. The F2 >= F1 invariant holds on
    // the raw (unnormalized) distances.
    let raw_args = |feature: &str| {
        [
            arg_s("kind", "voronoi"),
            arg_f("scale", 6.0),
            arg_s("feature", feature),
            arg_s("metric", "euclidean"),
            arg_s("norm", "0"),
        ]
    };
    run_blood(
        &sb,
        "s",
        SCRIPT_TEX_NOISE_VORONOI,
        true,
        &raw_args("f1"),
        prop,
    );
    let (_r, raw_f1) = render_cycles_exr(&sb, "s", "vor6f1raw.exr", 0, 32, 32, 1, prop);
    run_blood(
        &sb,
        "s",
        SCRIPT_TEX_NOISE_VORONOI,
        true,
        &raw_args("f2"),
        prop,
    );
    let (_r, raw_f2) = render_cycles_exr(&sb, "s", "vor6f2raw.exr", 0, 32, 32, 1, prop);
    let raw_mean_f1 = exr_rgb_mean(&raw_f1)[0];
    let raw_mean_f2 = exr_rgb_mean(&raw_f2)[0];
    assert!(
        raw_mean_f2 >= raw_mean_f1 - 1e-3,
        "{prop}: raw voronoi f2 mean {raw_mean_f2} unexpectedly below f1 mean {raw_mean_f1}"
    );
}

// ---------------------------------------------------------------------------
// P-BB-09D-S02-4: Procedural scale/bounds/determinism property
// ---------------------------------------------------------------------------

#[test]
fn t09d_s02_procedural_scale_property() {
    let prop = "P-BB-09D-S02-4";
    let Some(_w) = require_cycles(prop) else {
        return;
    };
    let sb = Sandbox::new("t09-s02-4").expect("sandbox");
    bb_property(
        prop,
        4,
        gens::tuple((gens::u32_range(0..=3), gens::u32_range(0..=2))),
        |_cx, val| {
            let (kind_idx, param_idx) = val;
            let kind = ["checker", "wave", "noise", "voronoi"][kind_idx as usize];
            let profile = ["sine", "saw", "tri"][param_idx as usize];
            let feature = ["f1", "f2", "distance_to_edge"][param_idx as usize];
            let base_scale = 2.0_f64;
            let double_scale = 4.0_f64;
            let args = [
                arg_s("kind", kind),
                arg_f("scale", base_scale),
                arg_s("profile", profile),
                arg_s("feature", feature),
            ];
            run_blood(&sb, "s", SCRIPT_TEX_PROP, true, &args, prop);
            let (_ra, exr_a) = render_cycles_exr(&sb, "s", "pbt_a.exr", 0, 24, 24, 1, prop);
            let (_rb, exr_b) = render_cycles_exr(&sb, "s", "pbt_b.exr", 0, 24, 24, 1, prop);
            let det = max_abs_diff_rgb(&exr_a, &exr_b);
            assert!(
                det <= 1e-5,
                "{prop}: {kind}/{param_idx}: repeat render differs by {det}"
            );
            let (lo, hi) = r_bounds(&exr_a);
            let mean = exr_rgb_mean(&exr_a)[0];
            let std = exr_rgb_stddev(&exr_a)[0];
            assert!(
                lo.is_finite() && hi.is_finite(),
                "{prop}: {kind}: non-finite bounds"
            );
            match kind {
                "checker" => {
                    assert!(
                        lo >= -0.02 && hi <= 1.02,
                        "{prop}: checker bounds {lo}..{hi}"
                    );
                    assert!(
                        lo < 0.2 && hi > 0.8,
                        "{prop}: checker not two-tone {lo}..{hi}"
                    );
                    assert!(std > 0.02, "{prop}: checker std {std}");
                    let base_trans =
                        row_runs(&exr_a, 12, 0.5, 2) + col_runs(&exr_a, 12, 0.5, 2) - 2;
                    let args2 = [
                        arg_s("kind", kind),
                        arg_f("scale", double_scale),
                        arg_s("profile", profile),
                        arg_s("feature", feature),
                    ];
                    run_blood(&sb, "s", SCRIPT_TEX_PROP, true, &args2, prop);
                    let (_rc, exr_c) =
                        render_cycles_exr(&sb, "s", "pbt_c.exr", 0, 24, 24, 1, prop);
                    let double_trans =
                        row_runs(&exr_c, 12, 0.5, 2) + col_runs(&exr_c, 12, 0.5, 2) - 2;
                    assert!(
                        base_trans >= 1,
                        "{prop}: checker base transitions {base_trans}"
                    );
                    assert!(
                        double_trans >= 2 * base_trans && double_trans <= 3 * base_trans + 1,
                        "{prop}: checker frequency doubling base={base_trans} double={double_trans}"
                    );
                }
                "wave" => {
                    assert!(
                        lo >= -0.05 && hi <= 1.05,
                        "{prop}: wave {profile} bounds {lo}..{hi}"
                    );
                    assert!(std > 0.02, "{prop}: wave {profile} std {std}");
                    if profile == "sine" {
                        let base_cross = row_mid_crossings(&exr_a, 12, 0.5);
                        let args2 = [
                            arg_s("kind", kind),
                            arg_f("scale", double_scale),
                            arg_s("profile", profile),
                            arg_s("feature", feature),
                        ];
                        run_blood(&sb, "s", SCRIPT_TEX_PROP, true, &args2, prop);
                        let (_rc, exr_c) =
                            render_cycles_exr(&sb, "s", "pbt_c.exr", 0, 24, 24, 1, prop);
                        let double_cross = row_mid_crossings(&exr_c, 12, 0.5);
                        assert!(
                            base_cross >= 2,
                            "{prop}: sine base crossings {base_cross}"
                        );
                        assert!(
                            double_cross > base_cross
                                && (double_cross as f64) >= 1.5 * base_cross as f64
                                && (double_cross as f64) <= 3.0 * base_cross as f64,
                            "{prop}: sine frequency doubling base={base_cross} double={double_cross}"
                        );
                    }
                }
                "noise" => {
                    assert!(
                        lo >= -0.02 && hi <= 1.02,
                        "{prop}: noise bounds {lo}..{hi}"
                    );
                    assert!(
                        (0.05..=0.95).contains(&mean),
                        "{prop}: noise mean {mean}"
                    );
                    assert!(std > 0.015, "{prop}: noise std {std}");
                    assert!(
                        distinct_quantized(&exr_a, 1000.0) >= 2,
                        "{prop}: noise lacks distinct values"
                    );
                }
                _ => {
                    assert!(
                        lo >= -0.01 && hi <= 5.0,
                        "{prop}: voronoi bounds {lo}..{hi}"
                    );
                    assert!(std > 0.015, "{prop}: voronoi std {std}");
                    assert!(
                        hi - lo > 0.02,
                        "{prop}: voronoi range {} too flat",
                        hi - lo
                    );
                    assert!(
                        distinct_quantized(&exr_a, 1000.0) >= 2,
                        "{prop}: voronoi lacks distinct values"
                    );
                }
            }
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-09D-S02-5: WhiteNoise, Magic, and Gabor EXR invariants
// ---------------------------------------------------------------------------

#[test]
fn t09d_s02_white_noise_magic_gabor_exr() {
    let prop = "P-BB-09D-S02-5";
    let Some(_w) = require_cycles(prop) else {
        return;
    };
    let sb = Sandbox::new("t09-s02-5").expect("sandbox");

    let white_args = |dims: &str| [arg_s("kind", "white"), arg_s("dims", dims)];
    run_blood(
        &sb,
        "s",
        SCRIPT_TEX_EXTRA,
        true,
        &white_args("3D"),
        prop,
    );
    let (_r, w3) = render_cycles_exr(&sb, "s", "w3.exr", 0, 24, 24, 1, prop);
    let (_r, w3b) = render_cycles_exr(&sb, "s", "w3b.exr", 0, 24, 24, 1, prop);
    let det = max_abs_diff_rgb(&w3, &w3b);
    assert!(det <= 1e-5, "{prop}: white noise repeat differs by {det}");
    let (lo, hi) = r_bounds(&w3);
    assert!(
        lo >= -0.02 && hi <= 1.02,
        "{prop}: white noise 3D bounds {lo}..{hi}"
    );
    let std3 = exr_rgb_stddev(&w3)[0];
    assert!(std3 > 0.1, "{prop}: white noise 3D stddev {std3}");
    assert!(
        distinct_quantized(&w3, 1000.0) >= 8,
        "{prop}: white noise 3D lacks distinct values"
    );
    let grad = mean_neighbor_grad_r(&w3);
    assert!(
        grad > 0.1,
        "{prop}: white noise 3D neighbors decorrelated grad {grad}"
    );
    assert!(
        max_rgb_spread(&w3) <= 0.02,
        "{prop}: white noise value must be grayscale"
    );

    run_blood(
        &sb,
        "s",
        SCRIPT_TEX_EXTRA,
        true,
        &white_args("1D"),
        prop,
    );
    let (_r, w1) = render_cycles_exr(&sb, "s", "w1.exr", 0, 24, 24, 1, prop);
    let (lo1, hi1) = r_bounds(&w1);
    assert!(
        lo1 >= -0.02 && hi1 <= 1.02,
        "{prop}: white noise 1D bounds {lo1}..{hi1}"
    );
    assert!(
        exr_rgb_stddev(&w1)[0] > 0.05,
        "{prop}: white noise 1D stddev too low"
    );
    assert!(
        distinct_quantized(&w1, 1000.0) >= 5,
        "{prop}: white noise 1D lacks distinct values"
    );
    let col_spread = values_spread(&col_values(&w1, 12));
    assert!(
        col_spread <= 1e-4,
        "{prop}: white noise 1D must be constant along y, spread {col_spread}"
    );
    let (_, _, _, row_max) = row_step_stats(&w1, 12);
    assert!(
        row_max > 0.05,
        "{prop}: white noise 1D does not vary along x, max step {row_max}"
    );

    for dims in ["2D", "4D"] {
        run_blood(
            &sb,
            "s",
            SCRIPT_TEX_EXTRA,
            true,
            &white_args(dims),
            prop,
        );
        let name = format!("w_{dims}.exr");
        let (_r, info) = render_cycles_exr(&sb, "s", &name, 0, 24, 24, 1, prop);
        let (lo_d, hi_d) = r_bounds(&info);
        assert!(
            lo_d >= -0.02 && hi_d <= 1.02,
            "{prop}: white noise {dims} bounds {lo_d}..{hi_d}"
        );
        assert!(
            exr_rgb_stddev(&info)[0] > 0.05,
            "{prop}: white noise {dims} stddev too low"
        );
        assert!(
            distinct_quantized(&info, 1000.0) >= 5,
            "{prop}: white noise {dims} lacks distinct values"
        );
    }

    let magic_args = |depth: i32| {
        [
            arg_s("kind", "magic"),
            arg_i("depth", depth),
            arg_f("scale", 4.0),
        ]
    };
    run_blood(
        &sb,
        "s",
        SCRIPT_TEX_EXTRA,
        true,
        &magic_args(1),
        prop,
    );
    let (_r, m1) = render_cycles_exr(&sb, "s", "magic1.exr", 0, 24, 24, 1, prop);
    run_blood(
        &sb,
        "s",
        SCRIPT_TEX_EXTRA,
        true,
        &magic_args(3),
        prop,
    );
    let (_r, m3) = render_cycles_exr(&sb, "s", "magic3.exr", 0, 24, 24, 1, prop);
    for (label, info) in [("magic1", &m1), ("magic3", &m3)] {
        let (lo_m, hi_m) = r_bounds(info);
        assert!(
            lo_m >= -0.02 && hi_m <= 1.02,
            "{prop}: {label}: bounds {lo_m}..{hi_m}"
        );
        assert!(
            exr_rgb_stddev(info)[0] > 0.02,
            "{prop}: {label}: stddev too low"
        );
        assert!(
            distinct_quantized(info, 1000.0) >= 8,
            "{prop}: {label}: lacks distinct values"
        );
    }
    let magic_diff = mean_abs_diff_r(&m1, &m3);
    assert!(
        magic_diff > 0.003,
        "{prop}: magic depth 1 vs 3 outputs too similar: {magic_diff}"
    );

    let gabor_args = |outlet: &str| {
        [
            arg_s("kind", "gabor"),
            arg_s("outlet", outlet),
            arg_f("scale", 4.0),
        ]
    };
    run_blood(
        &sb,
        "s",
        SCRIPT_TEX_EXTRA,
        true,
        &gabor_args("intensity"),
        prop,
    );
    let (_r, gi) = render_cycles_exr(&sb, "s", "gabor_i.exr", 0, 24, 24, 1, prop);
    let (lo_i, hi_i) = r_bounds(&gi);
    assert!(
        lo_i >= -0.05 && hi_i <= 5.0,
        "{prop}: gabor intensity bounds {lo_i}..{hi_i}"
    );
    assert!(
        exr_rgb_stddev(&gi)[0] > 0.01,
        "{prop}: gabor intensity stddev too low"
    );
    assert!(
        distinct_quantized(&gi, 1000.0) >= 5,
        "{prop}: gabor intensity lacks distinct values"
    );

    run_blood(
        &sb,
        "s",
        SCRIPT_TEX_EXTRA,
        true,
        &gabor_args("value"),
        prop,
    );
    let (_r, gv) = render_cycles_exr(&sb, "s", "gabor_v.exr", 0, 24, 24, 1, prop);
    let (lo_v, hi_v) = r_bounds(&gv);
    assert!(
        lo_v >= -2.0 && hi_v <= 2.0,
        "{prop}: gabor value bounds {lo_v}..{hi_v}"
    );
    assert!(
        hi_v - lo_v > 0.05,
        "{prop}: gabor value range {} too flat",
        hi_v - lo_v
    );
    assert!(
        exr_rgb_stddev(&gv)[0] > 0.005,
        "{prop}: gabor value stddev too low"
    );
    assert!(
        distinct_quantized(&gv, 1000.0) >= 3,
        "{prop}: gabor value lacks distinct values"
    );
}

// ---------------------------------------------------------------------------
// P-BB-09D-S02-6: Enum validation and save/reopen pixel determinism
// ---------------------------------------------------------------------------

#[test]
fn t09d_s02_procedural_enums_save_reopen_determinism() {
    let prop = "P-BB-09D-S02-6";
    let Some(_w) = require_cycles(prop) else {
        return;
    };
    let sb = Sandbox::new("t09-s02-6").expect("sandbox");

    let _ = run_blood_err(&sb, "s", SCRIPT_BAD_NODE, true, &[], prop);
    let _ = run_blood_err(&sb, "s", SCRIPT_BAD_ENUM, true, &[], prop);

    let res = run_blood(&sb, "s", SCRIPT_ALL_ENUMS, true, &[], prop);
    assert!(
        blood_stdout(&res).lines().any(|l| l == "VALID"),
        "{prop}: valid enum script did not report VALID"
    );

    let (_r, before) = render_cycles_exr(&sb, "s", "all_before.exr", 0, 24, 24, 1, prop);
    let (lo, hi) = r_bounds(&before);
    assert!(
        lo >= -0.02 && hi <= 1.02,
        "{prop}: checker live graph bounds {lo}..{hi}"
    );
    assert!(
        exr_rgb_stddev(&before)[0] > 0.1,
        "{prop}: live procedural graph looks flat before save"
    );
    assert!(
        hi - lo > 0.5,
        "{prop}: live procedural graph range {} too small",
        hi - lo
    );

    let blend = sb.path("all_proc.blend");
    let _ = rpc_ok(
        &sb,
        "s",
        "session.save",
        json!({ "path": blend, "copy": true }),
        prop,
    );
    let _ = rpc_ok(&sb, "s", "session.reset", json!({}), prop);
    let _ = rpc_ok(
        &sb,
        "s",
        "session.open",
        json!({ "path": blend }),
        prop,
    );

    let obs = run_blood(&sb, "s", SCRIPT_REOPEN_OBSERVE, false, &[], prop);
    assert!(
        blood_stdout(&obs).lines().any(|l| l == "REOPEN_OK"),
        "{prop}: AllProcedural material did not persist after reopen"
    );

    let (_r, after) = render_cycles_exr(&sb, "s", "all_after.exr", 0, 24, 24, 1, prop);
    let det = max_abs_diff_rgb(&before, &after);
    assert!(
        det <= 1e-5,
        "{prop}: save/reopen changed procedural pixels by {det}"
    );
    let (lo2, hi2) = r_bounds(&after);
    assert!(
        lo2 >= -0.02 && hi2 <= 1.02,
        "{prop}: post-reopen bounds {lo2}..{hi2}"
    );
    assert!(
        exr_rgb_stddev(&after)[0] > 0.1,
        "{prop}: live procedural graph looks flat after reopen"
    );
}
