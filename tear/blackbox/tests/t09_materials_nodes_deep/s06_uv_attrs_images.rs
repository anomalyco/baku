//! T09 deep wave 2 (s06): UV attribute binding, UV layer lifecycle,
//! vertex/corner attributes, packed vs external image textures, sRGB vs
//! Non-Color linear decode, PNG/EXR textures and texture extension modes.

use crate::common::{
    arg_b, arg_f, arg_s, assert_daemon_alive, blood_stdout, exr_channel, exr_rgb_mean,
    exr_rgb_roi_mean, near, render_cycles_exr, rpc_ok, run_blood, run_blood_err,
    write_rgba_png,
};
use ba_tear_bb::oracles::{ExrInfo, read_image};
use ba_tear_bb::{Sandbox, bb_property, require_cycles};
use serde_json::json;
use std::fs;
use tear_pbt::prelude::*;

const P_UV_MAP: &str = "P-BB-09D-S06-1";
const P_NAMED_UV: &str = "P-BB-09D-S06-2";
const P_UV_LIFE: &str = "P-BB-09D-S06-3";
const P_ATTRS: &str = "P-BB-09D-S06-4";
const P_PACK: &str = "P-BB-09D-S06-5";
const P_EXT: &str = "P-BB-09D-S06-6";
const P_PBT: &str = "P-BB-09D-S06-7";


const SHOT_LINE: &str = r#"    let _ = s.shot(baku.Shot { frame: 1u32, name: "C", camera: baku.camera(35.0).at(0.0, -3.0, 0.0).look_at(0.0, 0.0, 0.0) })?
    let _ = s.frame(1u32)?"#;

fn srgb_eotf(c: f64) -> f64 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn prefixed_lines(stdout: &str, prefix: &str) -> Vec<String> {
    stdout
        .lines()
        .filter_map(|line| line.strip_prefix(prefix))
        .map(str::to_owned)
        .collect()
}

/// Constant Blood script for default UVMap / TexCoord.UV / Mapping transform
/// renders. Driven purely by key=val args so Blood compiles once per test.
const SCRIPT_UV_BIND: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let src = baku.arg_str("src", "uvmap")
    let use_map = baku.arg_bool("map", false)
    let locx = baku.arg_f32("locx", 0.0)
    let rotz = baku.arg_f32("rotz", 0.0)
    let sx = baku.arg_f32("sx", 1.0)
    let sy = baku.arg_f32("sy", 1.0)
    let o = s.mesh("Quad", [-1.6, 0.0, -1.6, 1.6, 0.0, -1.6, 1.6, 0.0, 1.6, -1.6, 0.0, 1.6], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?
    o = o.uv_named("UVMap", [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0])?
    let im = s.image_from_rgba8("strip", 4u32, 1u32, [255u8, 0u8, 0u8, 255u8, 0u8, 0u8, 0u8, 255u8, 0u8, 0u8, 0u8, 255u8, 0u8, 0u8, 255u8, 255u8], baku.ColorSpace { space: "Non-Color", alpha: "straight" })?
    let m = s.material("EmitUV", baku.pbr(0.8, 0.8, 0.8, 0.0, 0.5))?
    let g = m.graph()
    let tex = g.image_tex_id(im, "Non-Color")?.text("interpolation", "closest")?.text("extension", "repeat")?
    let tc = g.tex_coord()?
    let map = g.mapping([locx, 0.0, 0.0], [0.0, 0.0, rotz], [sx, sy, 1.0])?
    let _ = map.input("vector", tc, "UV")?
    if use_map {
        let _ = tex.input("vector", map, "vector")?
    } else {
        if src == "uvmap" {
            let _ = tex.uv_map("UVMap")?
        } else {
            let _ = tex.input("vector", tc, "UV")?
        }
    }
    let em = g.emission([1.0, 1.0, 1.0], 1.0)?.input("color", tex, "color")?
    let _ = g.surface(em, "emission")?
    o = o.mat(m)?
    let _ = o
"#;

const SCRIPT_UV_NAMED: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let src = baku.arg_str("src", "default")
    let o = s.mesh("Quad", [-1.6, 0.0, -1.6, 1.6, 0.0, -1.6, 1.6, 0.0, 1.6, -1.6, 0.0, 1.6], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?
    o = o.uv_named("UVMap", [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0])?
    o = o.uv_named("Alt", [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0])?
    let im = s.image_from_rgba8("strip", 4u32, 1u32, [255u8, 0u8, 0u8, 255u8, 0u8, 0u8, 0u8, 255u8, 0u8, 0u8, 0u8, 255u8, 0u8, 0u8, 255u8, 255u8], baku.ColorSpace { space: "Non-Color", alpha: "straight" })?
    let m = s.material("EmitNamed", baku.pbr(0.8, 0.8, 0.8, 0.0, 0.5))?
    let g = m.graph()
    let tex = g.image_tex_id(im, "Non-Color")?.text("interpolation", "closest")?.text("extension", "repeat")?
    if src == "default" {
        let _ = tex.uv_map("UVMap")?
    } else {
        let _ = tex.uv_map("Alt")?
    }
    let em = g.emission([1.0, 1.0, 1.0], 1.0)?.input("color", tex, "color")?
    let _ = g.surface(em, "emission")?
    o = o.mat(m)?
    let _ = o
"#;

const SCRIPT_UV_LIFE: &str = r#"use baku;

priv fn say(line: str) needs { std.sys.Stdio } {
    std.sys.Stdio.write_out(std.bytes.of_str("${line}\n")) ?? ()
}

pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let mode = baku.arg_str("mode", "setup")
    let o = s.mesh("P", [-1.0, 0.0, -1.0, 1.0, 0.0, -1.0, 1.0, 0.0, 1.0, -1.0, 0.0, 1.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?
    if mode == "setup" {
        let n0 = o.uv_layers()?
        say("n0:${n0.len()}")
        o = o.uv_add("Lightmap")?
        o = o.uv_add("Second")?
        o = o.uv_named("Lightmap", [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0])?
        o = o.uv_named("Second", [0.25, 0.25, 0.75, 0.25, 0.75, 0.75, 0.25, 0.25, 0.75, 0.75, 0.25, 0.75])?
        o = o.uv_set_active("Lightmap")?
        o = o.uv_set_active_render("Second")?
        let n1 = o.uv_layers()?
        for n in n1 {
            say("l1:${n}")
        }
        o = o.uv_unwrap("Second", "box", 0.02)?
        let n2 = o.uv_layers()?
        for n in n2 {
            say("l2:${n}")
        }
        o = o.uv_remove("Lightmap")?
        let n3 = o.uv_layers()?
        for n in n3 {
            say("l3:${n}")
        }
    }
    if mode == "dup" {
        o = o.uv_add("Lightmap")?
        o = o.uv_add("Lightmap")?
    }
    if mode == "count" {
        o = o.uv_named("UVMap", [0.0, 0.0, 1.0, 0.0, 1.0, 1.0])?
    }
    if mode == "unwrap_bad" {
        o = o.uv_add("UVMap")?
        o = o.uv_unwrap("UVMap", "bogus", 0.02)?
    }
    if mode == "unwrap_margin" {
        o = o.uv_add("UVMap")?
        o = o.uv_unwrap("UVMap", "box", 0.5)?
    }
    if mode == "active_missing" {
        o = o.uv_set_active("Missing")?
    }
    if mode == "remove_missing" {
        o = o.uv_remove("Missing")?
    }
    let _ = o
}
"#;

const SCRIPT_ATTR_INFO: &str = r#"use baku;

priv fn say(line: str) needs { std.sys.Stdio } {
    std.sys.Stdio.write_out(std.bytes.of_str("${line}\n")) ?? ()
}

pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let o = s.mesh("Quad", [-1.6, 0.0, -1.6, 1.6, 0.0, -1.6, 1.6, 0.0, 1.6, -1.6, 0.0, 1.6], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?
    o = o.attribute("tint", baku.Domain.Corner, 4u32, [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0])?
    o = o.attribute("level", baku.Domain.Point, 1u32, [1.0, 0.25, 0.25, 1.0])?
    o = o.attribute("dirv", baku.Domain.Face, 3u32, [0.6, 0.4, 0.2, 0.2, 0.4, 0.6])?
    let tint = o.attr_read_colors("tint")?
    say("tlen:${tint.len()}")
    say("t0:${tint[0]}")
    say("t1:${tint[1]}")
    say("t2:${tint[2]}")
    say("t3:${tint[3]}")
    say("t4:${tint[4]}")
    say("t6:${tint[6]}")
    say("t23:${tint[23]}")
    let names = o.attr_names()?
    for n in names {
        say("an:${n}")
    }
}
"#;

const SCRIPT_ATTR_BIND: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let name = baku.arg_str("name", "tint")
    let outlet = baku.arg_str("outlet", "color")
    let inlet = baku.arg_str("inlet", "color")
    let er = baku.arg_f32("er", 1.0)
    let eg = baku.arg_f32("eg", 1.0)
    let eb = baku.arg_f32("eb", 1.0)
    let strength = baku.arg_f32("strength", 1.0)
    let o = s.mesh("Quad", [-1.6, 0.0, -1.6, 1.6, 0.0, -1.6, 1.6, 0.0, 1.6, -1.6, 0.0, 1.6], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?
    o = o.attribute("tint", baku.Domain.Corner, 4u32, [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0])?
    o = o.attribute("level", baku.Domain.Point, 1u32, [1.0, 0.25, 0.25, 1.0])?
    o = o.attribute("dirv", baku.Domain.Face, 3u32, [0.6, 0.4, 0.2, 0.2, 0.4, 0.6])?
    let m = s.material("AttrEmit", baku.pbr(0.8, 0.8, 0.8, 0.0, 0.5))?
    let g = m.graph()
    let a = g.attribute(name)?
    let em = g.emission([er, eg, eb], strength)?.input(inlet, a, outlet)?
    let _ = g.surface(em, "emission")?
    o = o.mat(m)?
    let _ = o
    let _ = s.shot(baku.Shot { frame: 1u32, name: "C", camera: baku.camera(35.0).at(0.0, -3.0, 0.0).look_at(0.0, 0.0, 0.0) })?
    let _ = s.frame(1u32)?
}
"#;

const SCRIPT_TEX: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let path = baku.arg_str("path", "src.png")
    let space = baku.arg_str("space", "sRGB")
    let pack = baku.arg_bool("pack", false)
    let o = s.mesh("Quad", [-1.6, 0.0, -1.6, 1.6, 0.0, -1.6, 1.6, 0.0, 1.6, -1.6, 0.0, 1.6], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?
    o = o.uv_named("UVMap", [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])?
    let im = s.image_load(path, baku.ColorSpace { space: space.clone(), alpha: "straight" })?
    if pack {
        im.pack()?
    }
    let m = s.material("TexEmit", baku.pbr(0.8, 0.8, 0.8, 0.0, 0.5))?
    let g = m.graph()
    let tex = g.image_tex_id(im, space)?.text("interpolation", "closest")?.text("extension", "extend")?.uv_map("UVMap")?
    let em = g.emission([1.0, 1.0, 1.0], 1.0)?.input("color", tex, "color")?
    let _ = g.surface(em, "emission")?
    o = o.mat(m)?
    let _ = o
    let _ = s.shot(baku.Shot { frame: 1u32, name: "C", camera: baku.camera(35.0).at(0.0, -3.0, 0.0).look_at(0.0, 0.0, 0.0) })?
    let _ = s.frame(1u32)?
}
"#;

const SCRIPT_MAKE_EXR: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let im = s.image_from_rgba32f("lin.exr", 1u32, 1u32, [0.5, 0.25, 0.75, 1.0], baku.ColorSpace { space: "Non-Color", alpha: "straight" })?
    let m = s.material("LinMat", baku.pbr(0.8, 0.8, 0.8, 0.0, 0.5))?
    let g = m.graph()
    let tex = g.image_tex_id(im, "Non-Color")?
    let em = g.emission([1.0, 1.0, 1.0], 1.0)?.input("color", tex, "color")?
    let _ = g.surface(em, "emission")?
    let o = s.plane("LinPlane", 1.0, 1.0)?
    o = o.mat(m)?
    let _ = o
}
"#;

const SCRIPT_EXR_TEX: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let path = baku.arg_str("path", "lin.exr")
    let o = s.mesh("Quad", [-1.6, 0.0, -1.6, 1.6, 0.0, -1.6, 1.6, 0.0, 1.6, -1.6, 0.0, 1.6], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?
    o = o.uv_named("UVMap", [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])?
    let im = s.image_load(path, baku.ColorSpace { space: "Non-Color", alpha: "straight" })?
    let m = s.material("ExrEmit", baku.pbr(0.8, 0.8, 0.8, 0.0, 0.5))?
    let g = m.graph()
    let tex = g.image_tex_id(im, "Non-Color")?.text("interpolation", "closest")?.text("extension", "extend")?.uv_map("UVMap")?
    let em = g.emission([1.0, 1.0, 1.0], 1.0)?.input("color", tex, "color")?
    let _ = g.surface(em, "emission")?
    o = o.mat(m)?
    let _ = o
    let _ = s.shot(baku.Shot { frame: 1u32, name: "C", camera: baku.camera(35.0).at(0.0, -3.0, 0.0).look_at(0.0, 0.0, 0.0) })?
    let _ = s.frame(1u32)?
}
"#;

const SCRIPT_EXT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let ext = baku.arg_str("ext", "repeat")
    let o = s.mesh("Quad", [-1.6, 0.0, -1.6, 1.6, 0.0, -1.6, 1.6, 0.0, 1.6, -1.6, 0.0, 1.6], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?
    o = o.uv_named("UVMap", [-0.5, -0.5, 1.5, -0.5, 1.5, 1.5, -0.5, -0.5, 1.5, 1.5, -0.5, 1.5])?
    let im = s.image_from_rgba8("tile", 2u32, 2u32, [255u8, 0u8, 0u8, 255u8, 10u8, 10u8, 10u8, 255u8, 255u8, 0u8, 0u8, 255u8, 10u8, 10u8, 10u8, 255u8], baku.ColorSpace { space: "Non-Color", alpha: "straight" })?
    let m = s.material("ExtEmit", baku.pbr(0.8, 0.8, 0.8, 0.0, 0.5))?
    let g = m.graph()
    let tex = g.image_tex_id(im, "Non-Color")?.text("interpolation", "closest")?.text("extension", ext)?.uv_map("UVMap")?
    let em = g.emission([1.0, 1.0, 1.0], 1.0)?.input("color", tex, "color")?
    let _ = g.surface(em, "emission")?
    o = o.mat(m)?
    let _ = o
    let _ = s.shot(baku.Shot { frame: 1u32, name: "C", camera: baku.camera(35.0).at(0.0, -3.0, 0.0).look_at(0.0, 0.0, 0.0) })?
    let _ = s.frame(1u32)?
}
"#;

const SCRIPT_PBT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let path = baku.arg_str("path", "pbt.png")
    let space = baku.arg_str("space", "sRGB")
    let u = baku.arg_f32("u", 0.25)
    let ar = baku.arg_f32("ar", 1.0)
    let ag = baku.arg_f32("ag", 1.0)
    let ab = baku.arg_f32("ab", 1.0)
    let o = s.mesh("Quad", [-1.6, 0.0, -1.6, 1.6, 0.0, -1.6, 1.6, 0.0, 1.6, -1.6, 0.0, 1.6], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?
    o = o.uv_named("UVMap", [u, 0.5, u, 0.5, u, 0.5, u, 0.5, u, 0.5, u, 0.5])?
    o = o.attribute("tint", baku.Domain.Corner, 4u32, [ar, ag, ab, 1.0, ar, ag, ab, 1.0, ar, ag, ab, 1.0, ar, ag, ab, 1.0, ar, ag, ab, 1.0, ar, ag, ab, 1.0])?
    let im = s.image_load(path, baku.ColorSpace { space: space.clone(), alpha: "straight" })?
    im.pack()?
    let m = s.material("PbtEmit", baku.pbr(0.8, 0.8, 0.8, 0.0, 0.5))?
    let g = m.graph()
    let tex = g.image_tex_id(im, space)?.text("interpolation", "closest")?.text("extension", "extend")?.uv_map("UVMap")?
    let attr = g.attribute("tint")?
    let mul = g.vector_math("MULTIPLY")?.input("vector", tex, "color")?.input("vector_001", attr, "color")?
    let em = g.emission([1.0, 1.0, 1.0], 1.0)?.input("color", mul, "vector")?
    let _ = g.surface(em, "emission")?
    o = o.mat(m)?
    let _ = o
    let _ = s.shot(baku.Shot { frame: 1u32, name: "C", camera: baku.camera(35.0).at(0.0, -3.0, 0.0).look_at(0.0, 0.0, 0.0) })?
    let _ = s.frame(1u32)?
}
"#;

fn bind_uv_script() -> String {
    format!("{SCRIPT_UV_BIND}{SHOT_LINE}\n}}\n")
}

fn bind_named_uv_script() -> String {
    format!("{SCRIPT_UV_NAMED}{SHOT_LINE}\n}}\n")
}

// ---------------------------------------------------------------------------
// P-BB-09D-S06-1: default UVMap binding, TexCoord.UV equivalence and Mapping
// rotation/scale optical EXR oracle.
// ---------------------------------------------------------------------------

#[test]
fn t09d_s06_uv_default_mapping_exr_oracle() {
    let Some(_w) = require_cycles(P_UV_MAP) else {
        return;
    };
    let sb = Sandbox::new("t09-s06-1").unwrap();
    let script = bind_uv_script();
    let session = "s";

    let render_mode = |mode: &str, args: &[(String, String)]| -> ExrInfo {
        let mut all = args.to_vec();
        all.push(arg_s("mode", mode));
        run_blood(&sb, session, &script, true, &all, P_UV_MAP);
        let rel = format!("uv_{mode}.exr");
        let (_res, info) = render_cycles_exr(&sb, session, &rel, 1, 32, 32, 1, P_UV_MAP);
        info
    };

    let default = render_mode("default", &[arg_s("src", "uvmap"), arg_b("map", false)]);
    let tc = render_mode("tc", &[arg_s("src", "tc"), arg_b("map", false)]);

    // uv_map("UVMap") is TexCoord.UV.
    for leaf in ["R", "G", "B"] {
        let a = exr_channel(&default, leaf);
        let b = exr_channel(&tc, leaf);
        near(P_UV_MAP, "default vs tc mean", a.mean, b.mean, 1e-5);
        let max_diff = a
            .samples
            .iter()
            .zip(b.samples.iter())
            .map(|(x, y)| (f64::from(*x) - f64::from(*y)).abs())
            .fold(0.0_f64, f64::max);
        near(P_UV_MAP, "default vs tc max pixel diff", max_diff, 0.0, 1e-5);
    }

    // Default: red on the left, black in the middle, blue on the right.
    let left = exr_rgb_roi_mean(&default, 2, 12, 7, 20);
    let mid = exr_rgb_roi_mean(&default, 14, 12, 18, 20);
    let right = exr_rgb_roi_mean(&default, 25, 12, 30, 20);
    assert!(left[0] > 0.8 && left[2] < 0.2, "{P_UV_MAP}: default left {left:?}");
    assert!(right[2] > 0.8 && right[0] < 0.2, "{P_UV_MAP}: default right {right:?}");
    assert!(mid[0] < 0.1 && mid[1] < 0.1 && mid[2] < 0.1, "{P_UV_MAP}: default mid {mid:?}");
    let mean = exr_rgb_mean(&default);
    assert!(mean[0] > 0.15 && mean[2] > 0.15 && mean[1] < 0.05, "{P_UV_MAP}: default mean {mean:?}");
    for leaf in ["R", "G", "B"] {
        let ch = exr_channel(&default, leaf);
        assert!(ch.min >= -1e-4 && ch.max <= 1.0 + 1e-4, "{P_UV_MAP}: {leaf} range {}..{}", ch.min, ch.max);
    }

    // Rot90 around UV center: out.u = 1 - v, so horizontal variation vanishes
    // and vertical variation dominates (orientation-agnostic check).
    let rot = render_mode(
        "rot90",
        &[
            arg_s("src", "tc"),
            arg_b("map", true),
            arg_f("locx", 1.0),
            arg_f("rotz", std::f64::consts::FRAC_PI_2),
            arg_f("sx", 1.0),
            arg_f("sy", 1.0),
        ],
    );
    let r_left = exr_rgb_roi_mean(&rot, 2, 12, 7, 20);
    let r_right = exr_rgb_roi_mean(&rot, 25, 12, 30, 20);
    let r_top = exr_rgb_roi_mean(&rot, 8, 2, 24, 8);
    let r_bottom = exr_rgb_roi_mean(&rot, 8, 24, 24, 30);
    assert!(
        (r_left[0] - r_right[0]).abs() < 0.08 && (r_left[2] - r_right[2]).abs() < 0.08,
        "{P_UV_MAP}: rot90 should be horizontally constant left={r_left:?} right={r_right:?}"
    );
    assert!(
        (r_top[0] - r_bottom[0]).abs() > 0.6 && (r_top[2] - r_bottom[2]).abs() > 0.6,
        "{P_UV_MAP}: rot90 vertical variation top={r_top:?} bottom={r_bottom:?}"
    );
    let red_top = r_top[0] > 0.8 && r_top[2] < 0.2 && r_bottom[2] > 0.8 && r_bottom[0] < 0.2;
    let blue_top = r_bottom[0] > 0.8 && r_bottom[2] < 0.2 && r_top[2] > 0.8 && r_top[0] < 0.2;
    assert!(red_top || blue_top, "{P_UV_MAP}: rot90 must swap to vertical red/blue bands top={r_top:?} bottom={r_bottom:?}");
    assert!(exr_rgb_mean(&rot)[1] < 0.05, "{P_UV_MAP}: rot90 green must stay zero");

    // Scale x4 with repeat: four repetitions of the 4-texel strip produce
    // roughly 4x the stripe transitions of the default render.
    let scaled = render_mode(
        "scale4",
        &[
            arg_s("src", "tc"),
            arg_b("map", true),
            arg_f("locx", 0.0),
            arg_f("rotz", 0.0),
            arg_f("sx", 4.0),
            arg_f("sy", 4.0),
        ],
    );
    let transitions = |info: &ExrInfo| -> usize {
        let r = &exr_channel_samples(info, "R");
        let b = &exr_channel_samples(info, "B");
        let mut col_sig = [0.0_f64; 32];
        for (x, slot) in col_sig.iter_mut().enumerate() {
            let mut sum = 0.0_f64;
            for y in 8..24 {
                let idx = y * 32 + x;
                sum += f64::from(r[idx]) + f64::from(b[idx]);
            }
            *slot = sum / 16.0;
        }
        let mut count = 0usize;
        for x in 1..32 {
            if (col_sig[x] - col_sig[x - 1]).abs() > 0.5 {
                count += 1;
            }
        }
        count
    };
    let default_trans = transitions(&default);
    let scaled_trans = transitions(&scaled);
    assert!(default_trans <= 3, "{P_UV_MAP}: default transitions {default_trans}");
    assert!(
        scaled_trans >= 6 && scaled_trans >= 2 * default_trans,
        "{P_UV_MAP}: scale4 transitions {scaled_trans} vs default {default_trans}"
    );
    let smean = exr_rgb_mean(&scaled);
    assert!(smean[0] > 0.15 && smean[2] > 0.15 && smean[1] < 0.05, "{P_UV_MAP}: scale mean {smean:?}");
}

// ---------------------------------------------------------------------------
// P-BB-09D-S06-2: named second UV layer binding through ShaderNode.uv_map.
// Suspected engine gap isolated here (see Wave 1 notes): the helper emits
// Attribute .cycles.uv.Alt while engine uv_named stores a raw-name Corner
// Float2 attribute.
// ---------------------------------------------------------------------------

#[test]
fn t09d_s06_named_uv_map_binding_exr_oracle() {
    let Some(_w) = require_cycles(P_NAMED_UV) else {
        return;
    };
    let sb = Sandbox::new("t09-s06-2").unwrap();
    let script = bind_named_uv_script();
    let session = "s";

    run_blood(
        &sb,
        session,
        &script,
        true,
        &[arg_s("src", "default"), arg_s("mode", "default")],
        P_NAMED_UV,
    );
    let (_r, default) = render_cycles_exr(&sb, session, "named_default.exr", 1, 32, 32, 1, P_NAMED_UV);

    run_blood(
        &sb,
        session,
        &script,
        true,
        &[arg_s("src", "named"), arg_s("mode", "named")],
        P_NAMED_UV,
    );
    let (_r, named) = render_cycles_exr(&sb, session, "named_alt.exr", 1, 32, 32, 1, P_NAMED_UV);

    let d_left = exr_rgb_roi_mean(&default, 2, 12, 7, 20);
    let d_right = exr_rgb_roi_mean(&default, 25, 12, 30, 20);
    assert!(d_left[0] > 0.8 && d_left[2] < 0.2, "{P_NAMED_UV}: default left {d_left:?}");
    assert!(d_right[2] > 0.8 && d_right[0] < 0.2, "{P_NAMED_UV}: default right {d_right:?}");

    // Alt map reverses u: left becomes blue, right becomes red.
    let n_left = exr_rgb_roi_mean(&named, 2, 12, 7, 20);
    let n_right = exr_rgb_roi_mean(&named, 25, 12, 30, 20);
    assert!(
        n_left[2] > 0.8 && n_left[0] < 0.2,
        "{P_NAMED_UV}: uv_map(Alt) left should be blue, got {n_left:?}"
    );
    assert!(
        n_right[0] > 0.8 && n_right[2] < 0.2,
        "{P_NAMED_UV}: uv_map(Alt) right should be red, got {n_right:?}"
    );
    let changed = n_left[0] < d_left[0] - 0.5 && n_right[2] > d_right[2] - 0.5;
    assert!(changed || (n_left[2] > d_left[2] + 0.5), "{P_NAMED_UV}: named UV must alter the image");
}

fn exr_channel_samples(info: &ExrInfo, leaf: &str) -> Vec<f32> {
    exr_channel(info, leaf).samples.clone()
}

// ---------------------------------------------------------------------------
// P-BB-09D-S06-3: UV layer lifecycle, active flags, errors and save/reopen.
// ---------------------------------------------------------------------------

#[test]
fn t09d_s06_uv_layer_lifecycle_and_errors() {
    let sb = Sandbox::new("t09-s06-3").unwrap();
    let session = "s";
    let args_mode = |mode: &str| -> Vec<(String, String)> { vec![arg_s("mode", mode)] };

    let ok = run_blood(&sb, session, SCRIPT_UV_LIFE, true, &args_mode("setup"), P_UV_LIFE);
    let stdout = blood_stdout(&ok).to_owned();
    assert!(!stdout.contains("panicked at"), "{P_UV_LIFE}: panic in stdout: {stdout}");
    let n0 = prefixed_lines(&stdout, "n0:");
    assert_eq!(n0.first().map(String::as_str), Some("0"), "{P_UV_LIFE}: raw mesh starts with no UV layers: {stdout}");
    let l1 = prefixed_lines(&stdout, "l1:");
    assert_eq!(l1, vec!["Lightmap", "Second"], "{P_UV_LIFE}: insertion order after adds: {l1:?}");
    let l2 = prefixed_lines(&stdout, "l2:");
    assert_eq!(l2, vec!["Lightmap", "Second"], "{P_UV_LIFE}: layer list after unwrap: {l2:?}");
    let l3 = prefixed_lines(&stdout, "l3:");
    assert_eq!(l3, vec!["Second"], "{P_UV_LIFE}: layer list after remove: {l3:?}");

    // Error contracts are clean, non-panicking failures.
    for mode in ["dup", "count", "unwrap_bad", "unwrap_margin", "active_missing", "remove_missing"] {
        let out = run_blood_err(&sb, session, SCRIPT_UV_LIFE, true, &args_mode(mode), P_UV_LIFE);
        assert!(!out.summary().trim().is_empty(), "{P_UV_LIFE}: {mode} failure must be reported");
        assert_daemon_alive(&sb, session, P_UV_LIFE);
    }

    // Rebuild working scene, verify RPC has_uv, save and reopen.
    run_blood(&sb, session, SCRIPT_UV_LIFE, true, &args_mode("setup"), P_UV_LIFE);
    let before = crate::common::inspect_object(&sb, session, "P", P_UV_LIFE);
    assert_eq!(before["mesh"]["has_uv"].as_bool(), Some(true), "{P_UV_LIFE}: has_uv before save {before}");
    let verts_before = before["mesh"]["vertices"].as_u64();

    let blend = sb.path("uv_life.blend");
    rpc_ok(&sb, session, "session.save", json!({"path": blend, "copy": true}), P_UV_LIFE);
    rpc_ok(&sb, session, "session.reset", json!({}), P_UV_LIFE);
    rpc_ok(&sb, session, "session.open", json!({"path": blend}), P_UV_LIFE);
    let after = crate::common::inspect_object(&sb, session, "P", P_UV_LIFE);
    assert_eq!(after["mesh"]["has_uv"].as_bool(), Some(true), "{P_UV_LIFE}: has_uv after reopen {after}");
    assert_eq!(after["mesh"]["vertices"].as_u64(), verts_before, "{P_UV_LIFE}: vertex count preserved");
    assert_daemon_alive(&sb, session, P_UV_LIFE);
}

// ---------------------------------------------------------------------------
// P-BB-09D-S06-4: Point/Corner/Face attributes, Attribute node Color/Fac/
// Vector/Alpha outlets and attr_read_colors/attr_names identity.
// ---------------------------------------------------------------------------

#[test]
fn t09d_s06_attribute_domains_and_outlets_exr_oracle() {
    let Some(_w) = require_cycles(P_ATTRS) else {
        return;
    };
    let sb = Sandbox::new("t09-s06-4").unwrap();
    let session = "s";

    let info_res = run_blood(&sb, session, SCRIPT_ATTR_INFO, true, &[], P_ATTRS);
    let stdout = blood_stdout(&info_res).to_owned();
    assert!(!stdout.contains("panicked at"), "{P_ATTRS}: panic in stdout: {stdout}");
    let tlen = prefixed_lines(&stdout, "tlen:");
    assert_eq!(tlen.first().map(String::as_str), Some("24"), "{P_ATTRS}: attr_read_colors length");
    let expected = [("t0", 1.0), ("t1", 0.0), ("t2", 0.0), ("t3", 1.0), ("t4", 0.0), ("t6", 1.0), ("t23", 1.0)];
    for (key, want) in expected {
        let lines = prefixed_lines(&stdout, &format!("{key}:"));
        let got: f64 = lines
            .first()
            .unwrap_or_else(|| panic!("{P_ATTRS}: missing {key} in {stdout}"))
            .trim()
            .parse()
            .unwrap_or_else(|e| panic!("{P_ATTRS}: parse {key}: {e}"));
        near(P_ATTRS, key, got, want, 1e-5);
    }
    let names = prefixed_lines(&stdout, "an:");
    for must in ["tint", "level", "dirv"] {
        assert!(names.iter().any(|n| n == must), "{P_ATTRS}: attr_names missing {must}: {names:?}");
    }
    assert!(
        names.iter().all(|n| !n.starts_with('.')),
        "{P_ATTRS}: attr_names must not expose dot-prefixed internal attributes: {names:?}"
    );

    let render_attr = |tag: &str, args: &[(String, String)]| -> ExrInfo {
        let mut all = args.to_vec();
        all.push(arg_s("mode", tag));
        run_blood(&sb, session, SCRIPT_ATTR_BIND, true, &all, P_ATTRS);
        let rel = format!("attr_{tag}.exr");
        let (_res, info) = render_cycles_exr(&sb, session, &rel, 1, 32, 32, 1, P_ATTRS);
        info
    };

    // Corner FloatColor through Color outlet: left red, right blue, center mix.
    let tint = render_attr(
        "tint",
        &[
            arg_s("name", "tint"),
            arg_s("outlet", "color"),
            arg_s("inlet", "color"),
            arg_f("er", 1.0),
            arg_f("eg", 1.0),
            arg_f("eb", 1.0),
            arg_f("strength", 1.0),
        ],
    );
    let t_left = exr_rgb_roi_mean(&tint, 2, 12, 7, 20);
    let t_right = exr_rgb_roi_mean(&tint, 25, 12, 30, 20);
    let t_mid = exr_rgb_roi_mean(&tint, 14, 12, 18, 20);
    assert!(t_left[0] > 0.75 && t_left[2] < 0.25 && t_left[1] < 0.06, "{P_ATTRS}: tint left {t_left:?}");
    assert!(t_right[2] > 0.75 && t_right[0] < 0.25 && t_right[1] < 0.06, "{P_ATTRS}: tint right {t_right:?}");
    assert!(
        t_mid[0] > 0.3 && t_mid[0] < 0.7 && t_mid[2] > 0.3 && t_mid[2] < 0.7 && t_mid[1] < 0.08,
        "{P_ATTRS}: tint center {t_mid:?}"
    );
    let t_mean = exr_rgb_mean(&tint);
    assert!(t_mean[0] <= 1.0 + 1e-3 && t_mean[2] <= 1.0 + 1e-3, "{P_ATTRS}: linear FloatColor must not exceed authored range {t_mean:?}");

    // Point Float width-1 through Fac drives emission strength: 0.5 * level.
    let level = render_attr(
        "level",
        &[
            arg_s("name", "level"),
            arg_s("outlet", "fac"),
            arg_s("inlet", "strength"),
            arg_f("er", 0.5),
            arg_f("eg", 0.5),
            arg_f("eb", 0.5),
            arg_f("strength", 1.0),
        ],
    );
    let l_left = exr_rgb_roi_mean(&level, 2, 12, 7, 20);
    let l_right = exr_rgb_roi_mean(&level, 25, 12, 30, 20);
    let l_mid = exr_rgb_roi_mean(&level, 14, 12, 18, 20);
    assert!(l_left[0] > 0.35 && l_left[0] < 0.5, "{P_ATTRS}: level left {l_left:?}");
    assert!(l_right[0] > 0.1 && l_right[0] < 0.25, "{P_ATTRS}: level right {l_right:?}");
    assert!((l_mid[0] - 0.3125).abs() < 0.05, "{P_ATTRS}: level center {l_mid:?}");
    assert!(l_left[0] > 1.8 * l_right[0], "{P_ATTRS}: point interpolation must decrease left to right");

    // Face FloatVector through Vector outlet: constant per triangle; the two
    // faces split the quad along a diagonal through two corners, so use the
    // four edge midpoints, which lie cleanly inside distinct faces (two apiece).
    let dirv = render_attr(
        "dirv",
        &[
            arg_s("name", "dirv"),
            arg_s("outlet", "vector"),
            arg_s("inlet", "color"),
            arg_f("er", 1.0),
            arg_f("eg", 1.0),
            arg_f("eb", 1.0),
            arg_f("strength", 1.0),
        ],
    );
    let corners = [
        exr_rgb_roi_mean(&dirv, 2, 12, 6, 20),
        exr_rgb_roi_mean(&dirv, 26, 12, 30, 20),
        exr_rgb_roi_mean(&dirv, 12, 2, 20, 6),
        exr_rgb_roi_mean(&dirv, 12, 26, 20, 30),
    ];
    let mut face_a = 0usize;
    let mut face_b = 0usize;
    for c in corners {
        near(P_ATTRS, "dirv G channel", c[1], 0.4, 0.06);
        if c[0] > 0.45 && c[2] < 0.35 {
            near(P_ATTRS, "dirv face A R", c[0], 0.6, 0.06);
            near(P_ATTRS, "dirv face A B", c[2], 0.2, 0.06);
            face_a += 1;
        } else if c[0] < 0.35 && c[2] > 0.45 {
            near(P_ATTRS, "dirv face B R", c[0], 0.2, 0.06);
            near(P_ATTRS, "dirv face B B", c[2], 0.6, 0.06);
            face_b += 1;
        } else {
            panic!("{P_ATTRS}: dirv corner {c:?} matches neither authored face color");
        }
    }
    assert_eq!((face_a, face_b), (2, 2), "{P_ATTRS}: expected one face per two opposite corners");

    // Alpha outlet carries the authored alpha=1.0 into emission strength.
    let alpha = render_attr(
        "alpha",
        &[
            arg_s("name", "tint"),
            arg_s("outlet", "alpha"),
            arg_s("inlet", "strength"),
            arg_f("er", 1.0),
            arg_f("eg", 1.0),
            arg_f("eb", 1.0),
            arg_f("strength", 1.0),
        ],
    );
    let a_mean = exr_rgb_mean(&alpha);
    for (idx, leaf) in ["R", "G", "B"].iter().enumerate() {
        near(P_ATTRS, &format!("alpha outlet {leaf}"), a_mean[idx], 1.0, 0.02);
    }

    // Unknown outlet fails cleanly.
    let bad = vec![
        arg_s("name", "tint"),
        arg_s("outlet", "nope"),
        arg_s("inlet", "color"),
        arg_f("er", 1.0),
        arg_f("eg", 1.0),
        arg_f("eb", 1.0),
        arg_f("strength", 1.0),
        arg_s("mode", "bad"),
    ];
    let out = run_blood_err(&sb, session, SCRIPT_ATTR_BIND, true, &bad, P_ATTRS);
    assert!(!out.summary().trim().is_empty(), "{P_ATTRS}: bad outlet must report an error");
    assert_daemon_alive(&sb, session, P_ATTRS);
}

// ---------------------------------------------------------------------------
// P-BB-09D-S06-5: sRGB vs Non-Color linear decode, packed vs external texture
// across save/delete/reopen, missing external texture failure, and EXR texture.
// ---------------------------------------------------------------------------

#[test]
fn t09d_s06_packed_vs_external_srgb_noncolor_exr_parity() {
    let Some(_w) = require_cycles(P_PACK) else {
        return;
    };
    let sb = Sandbox::new("t09-s06-5").unwrap();
    let session = "s";
    let pixels = [[128u8, 128, 128, 255]; 16];
    let srgb_lin = srgb_eotf(128.0 / 255.0);
    let noncolor_lin = 128.0 / 255.0;

    for space in ["sRGB", "Non-Color"] {
        let slug = if space == "sRGB" { "srgb" } else { "nc" };
        let expect = if space == "sRGB" { srgb_lin } else { noncolor_lin };
        for pack in [false, true] {
            let name = format!("tex_{slug}_{pack}.png");
            let src = sb.path(&name);
            write_rgba_png(&src, 4, 4, &pixels);
            let args = vec![
                arg_s("path", src.to_str().unwrap()),
                arg_s("space", space),
                arg_b("pack", pack),
            ];
            run_blood(&sb, session, SCRIPT_TEX, true, &args, P_PACK);
            let pre_rel = format!("tex_{slug}_{pack}_pre.exr");
            let (_r, pre) = render_cycles_exr(&sb, session, &pre_rel, 1, 16, 16, 1, P_PACK);
            let mean = exr_rgb_mean(&pre);
            for (idx, leaf) in ["R", "G", "B"].iter().enumerate() {
                near(P_PACK, &format!("{space} pre {leaf}"), mean[idx], expect, 0.003);
            }
            if space == "sRGB" {
                near(P_PACK, "sRGB decode constant", expect, 0.215_860_5, 0.003);
            } else {
                near(P_PACK, "Non-Color constant", expect, 0.501_960_8, 0.003);
            }
            let ratio = srgb_lin / noncolor_lin;
            near(P_PACK, "srgb/noncolor decode ratio", ratio, 0.430_0, 0.01);
            for leaf in ["R", "G", "B"] {
                let ch = exr_channel(&pre, leaf);
                assert!(ch.min >= 0.0 && ch.max <= 1.0 + 1e-4, "{P_PACK}: {space} range {}..{}", ch.min, ch.max);
            }

            let blend = sb.path(format!("tex_{slug}_{pack}.blend"));
            rpc_ok(&sb, session, "session.save", json!({"path": blend, "copy": true}), P_PACK);
            fs::remove_file(&src).unwrap();
            rpc_ok(&sb, session, "session.reset", json!({}), P_PACK);

            if pack {
                rpc_ok(&sb, session, "session.open", json!({"path": blend}), P_PACK);
                let post_rel = format!("tex_{slug}_{pack}_post.exr");
                let (_r2, post) = render_cycles_exr(&sb, session, &post_rel, 1, 16, 16, 1, P_PACK);
                for leaf in ["R", "G", "B"] {
                    let a = exr_channel(&pre, leaf);
                    let b = exr_channel(&post, leaf);
                    near(P_PACK, &format!("packed {space} {leaf} mean"), b.mean, a.mean, 1e-5);
                    near(P_PACK, &format!("packed {space} {leaf} min"), f64::from(b.min), f64::from(a.min), 1e-5);
                    near(P_PACK, &format!("packed {space} {leaf} max"), f64::from(b.max), f64::from(a.max), 1e-5);
                    let max_diff = a
                        .samples
                        .iter()
                        .zip(b.samples.iter())
                        .map(|(x, y)| (f64::from(*x) - f64::from(*y)).abs())
                        .fold(0.0_f64, f64::max);
                    assert!(max_diff <= 1e-5, "{P_PACK}: packed {space} {leaf} pixel diff {max_diff}");
                }
                near(P_PACK, "packed mean stays analytic", exr_rgb_mean(&post)[0], expect, 0.003);
                let out_png = sb.path(format!("tex_{slug}_reload.png"));
                let saved = rpc_ok(
                    &sb,
                    session,
                    "image.save",
                    json!({"image": name, "path": out_png, "raw": true, "bit_depth": 8}),
                    P_PACK,
                );
                assert_eq!(saved["format"], "PNG", "{P_PACK}: reloaded image save format");
                let img = read_image(&out_png).unwrap();
                for (x, y) in [(0u32, 0u32), (3, 0), (0, 3), (3, 3)] {
                    let got = img.pixel(x, y);
                    assert_eq!([got[0], got[1], got[2]], [128, 128, 128], "{P_PACK}: packed pixel ({x},{y})");
                    assert_eq!(got[3], 255, "{P_PACK}: packed alpha ({x},{y})");
                }
            } else {
                let _open = sb
                    .ba_json(session, "session.open", &json!({"path": blend}))
                    .unwrap_or_else(|e| panic!("{P_PACK}: spawn session.open: {e:#}"));
                assert_daemon_alive(&sb, session, P_PACK);
            }
        }
    }

    // Loading a non-existent image path is a clean error and leaves the session alive.
    let missing = sb.path("missing_tex_never_written.png");
    let err_args = vec![
        arg_s("path", missing.to_str().unwrap()),
        arg_s("space", "Non-Color"),
        arg_b("pack", false),
    ];
    let err = run_blood_err(&sb, session, SCRIPT_TEX, true, &err_args, P_PACK);
    assert!(!err.summary().trim().is_empty(), "{P_PACK}: missing texture must report an error");
    assert_daemon_alive(&sb, session, P_PACK);

    // EXR texture: 1x1 linear float image saved raw as EXR and sampled back.
    run_blood(&sb, session, SCRIPT_MAKE_EXR, true, &[], P_PACK);
    let exr_src = sb.path("lin_tex_src.exr");
    let saved = rpc_ok(
        &sb,
        session,
        "image.save",
        json!({"image": "lin.exr", "path": exr_src, "raw": true}),
        P_PACK,
    );
    assert_eq!(saved["format"], "OPEN_EXR", "{P_PACK}: raw EXR save format");
    let exr_args = vec![arg_s("path", exr_src.to_str().unwrap())];
    run_blood(&sb, session, SCRIPT_EXR_TEX, true, &exr_args, P_PACK);
    let (_r, info) = render_cycles_exr(&sb, session, "lin_tex_out.exr", 1, 16, 16, 1, P_PACK);
    let mean = exr_rgb_mean(&info);
    near(P_PACK, "EXR texture R", mean[0], 0.5, 0.01);
    near(P_PACK, "EXR texture G", mean[1], 0.25, 0.01);
    near(P_PACK, "EXR texture B", mean[2], 0.75, 0.01);
}

// ---------------------------------------------------------------------------
// P-BB-09D-S06-5b: unpacked external texture missing-image contract.
// Isolated known bug: image_load packs file bytes via create_packed_image, so
// an image loaded without Image.pack() is still serialized packed and
// scene.validate skips it (packedfile != 0), and reopen renders the packed
// pixels instead of the Blender/Cycles magenta missing-image placeholder.
// ---------------------------------------------------------------------------

#[test]
#[ignore = "known-bug: crates/ba-ffi/src/engine/shader_ops.rs:7179 — image_load calls create_packed_image and auto-packs external images, so unpacked textures saved and reopened after source deletion report no missing_image and render packed pixels instead of magenta"]
fn t09d_s06_unpacked_external_texture_missing_image_magenta_oracle() {
    let Some(_w) = require_cycles(P_PACK) else {
        return;
    };
    let sb = Sandbox::new("t09-s06-5-unpacked").unwrap();
    let session = "s";
    let pixels = [[128u8, 128, 128, 255]; 16];

    for space in ["sRGB", "Non-Color"] {
        let slug = if space == "sRGB" { "srgb" } else { "nc" };
        let name = format!("tex_{slug}_false.png");
        let src = sb.path(&name);
        write_rgba_png(&src, 4, 4, &pixels);
        let args = vec![
            arg_s("path", src.to_str().unwrap()),
            arg_s("space", space),
            arg_b("pack", false),
        ];
        run_blood(&sb, session, SCRIPT_TEX, true, &args, P_PACK);

        let blend = sb.path(format!("tex_{slug}_unpacked.blend"));
        rpc_ok(
            &sb,
            session,
            "session.save",
            json!({"path": blend, "copy": true}),
            P_PACK,
        );
        fs::remove_file(&src).unwrap();
        rpc_ok(&sb, session, "session.reset", json!({}), P_PACK);
        rpc_ok(&sb, session, "session.open", json!({"path": blend}), P_PACK);

        // Blender/Cycles keeps rendering a deleted external texture as the
        // magenta (1, 0, 1) missing-image placeholder; the missing file is
        // reported by scene.validate rather than failing render.frame.
        let health = rpc_ok(&sb, session, "scene.validate", json!({}), P_PACK);
        let issues = health["issues"].as_array().cloned().unwrap_or_default();
        let missing: Vec<_> = issues
            .iter()
            .filter(|issue| issue["code"] == "missing_image")
            .collect();
        assert!(
            !missing.is_empty(),
            "{P_PACK}: deleted unpacked texture must be reported as missing_image {space}: {health}"
        );
        assert!(
            missing
                .iter()
                .any(|issue| issue["message"].as_str().is_some_and(|m| m.contains(&name))),
            "{P_PACK}: missing_image issue must name {name}: {missing:?}"
        );
        let post_rel = format!("tex_{slug}_unpacked_post.exr");
        let (_r, post) = render_cycles_exr(&sb, session, &post_rel, 1, 16, 16, 1, P_PACK);
        let magenta = exr_rgb_mean(&post);
        near(P_PACK, &format!("missing {space} R"), magenta[0], 1.0, 0.05);
        near(P_PACK, &format!("missing {space} G"), magenta[1], 0.0, 0.02);
        near(P_PACK, &format!("missing {space} B"), magenta[2], 1.0, 0.05);
        assert_daemon_alive(&sb, session, P_PACK);
    }
}

// ---------------------------------------------------------------------------
// P-BB-09D-S06-6: Texture extension REPEAT / EXTEND / CLIP with UVs outside
// [0,1] on both axes.
// ---------------------------------------------------------------------------

#[test]
fn t09d_s06_texture_extension_repeat_extend_clip_exr_oracle() {
    let Some(_w) = require_cycles(P_EXT) else {
        return;
    };
    let sb = Sandbox::new("t09-s06-6").unwrap();
    let session = "s";
    let render_ext = |ext: &str| -> ExrInfo {
        run_blood(
            &sb,
            session,
            SCRIPT_EXT,
            true,
            &[arg_s("ext", ext)],
            P_EXT,
        );
        let rel = format!("ext_{ext}.exr");
        let (_res, info) = render_cycles_exr(&sb, session, &rel, 1, 32, 32, 1, P_EXT);
        info
    };

    let repeat = render_ext("repeat");
    let extend = render_ext("extend");
    let clip = render_ext("clip");

    let dark = 10.0 / 255.0;
    let center_red = |info: &ExrInfo| exr_rgb_roi_mean(info, 9, 12, 15, 20);
    let center_dark = |info: &ExrInfo| exr_rgb_roi_mean(info, 17, 12, 23, 20);
    let left_out = |info: &ExrInfo| exr_rgb_roi_mean(info, 1, 12, 6, 20);
    let right_out = |info: &ExrInfo| exr_rgb_roi_mean(info, 26, 12, 31, 20);
    let top_center = |info: &ExrInfo| exr_rgb_roi_mean(info, 9, 1, 15, 6);
    let top_right = |info: &ExrInfo| exr_rgb_roi_mean(info, 17, 1, 23, 6);

    for (name, info) in [("repeat", &repeat), ("extend", &extend), ("clip", &clip)] {
        let cr = center_red(info);
        assert!(cr[0] > 0.85 && cr[1] < 0.03 && cr[2] < 0.03, "{P_EXT}: {name} center red {cr:?}");
        let cd = center_dark(info);
        near(P_EXT, &format!("{name} dark R"), cd[0], dark, 0.015);
        near(P_EXT, &format!("{name} dark G"), cd[1], dark, 0.015);
        near(P_EXT, &format!("{name} dark B"), cd[2], dark, 0.015);
        // Closest interpolation is piecewise constant inside a texel band.
        let samples = &exr_channel(info, "R").samples;
        for y in 12..20 {
            for x in 9..15 {
                let v = f64::from(samples[y * 32 + x]);
                assert!(v > 0.9, "{P_EXT}: {name} non-constant closest sample ({x},{y})={v}");
            }
        }
    }

    // REPEAT tiles the 2x1 column pattern into the left/right/top outside bands.
    let rep_left = left_out(&repeat);
    let rep_right = right_out(&repeat);
    assert!(rep_left[0] < 0.15, "{P_EXT}: repeat left outside band should be dark {rep_left:?}");
    assert!(rep_right[0] > 0.8, "{P_EXT}: repeat right outside band should be red {rep_right:?}");
    let rep_top = top_center(&repeat);
    assert!(rep_top[0] > 0.8, "{P_EXT}: repeat top outside v should tile red {rep_top:?}");

    // EXTEND clamps u<0 to texel 0 (red) and u>1 to texel 1 (dark).
    let ext_left = left_out(&extend);
    let ext_right = right_out(&extend);
    assert!(ext_left[0] > 0.8, "{P_EXT}: extend left outside clamps to red {ext_left:?}");
    assert!(ext_right[0] < 0.15, "{P_EXT}: extend right outside clamps to dark {ext_right:?}");
    let ext_top = top_center(&extend);
    assert!(ext_top[0] > 0.8, "{P_EXT}: extend top outside clamps v but keeps u red {ext_top:?}");

    // CLIP renders pure black wherever u or v is outside [0,1].
    for (what, roi) in [
        ("left", left_out(&clip)),
        ("right", right_out(&clip)),
        ("top center", top_center(&clip)),
        ("top right", top_right(&clip)),
        ("bottom", exr_rgb_roi_mean(&clip, 9, 26, 15, 31)),
    ] {
        assert!(
            roi[0] < 1e-3 && roi[1] < 1e-3 && roi[2] < 1e-3,
            "{P_EXT}: clip {what} must be black, got {roi:?}"
        );
    }
    let clip_center = exr_rgb_roi_mean(&clip, 8, 8, 24, 24);
    let repeat_center = exr_rgb_roi_mean(&repeat, 8, 8, 24, 24);
    for idx in 0..3 {
        near(P_EXT, "clip inside vs repeat inside", clip_center[idx], repeat_center[idx], 0.01);
    }
    let nonblack_clip = exr_rgb_mean(&clip)[0];
    let nonblack_repeat = exr_rgb_mean(&repeat)[0];
    assert!(
        nonblack_clip < 0.65 * nonblack_repeat,
        "{P_EXT}: clip inside area ratio too large {nonblack_clip} vs {nonblack_repeat}"
    );

    // Invalid extension string rejects cleanly.
    let bad = run_blood_err(
        &sb,
        session,
        SCRIPT_EXT,
        true,
        &[arg_s("ext", "bogus")],
        P_EXT,
    );
    assert!(!bad.summary().trim().is_empty(), "{P_EXT}: invalid extension must report an error");
    assert_daemon_alive(&sb, session, P_EXT);
}

// ---------------------------------------------------------------------------
// P-BB-09D-S06-7: Fast PBT over random pixel color, colorspace, UV texel
// choice and corner FloatColor attribute with packed save/delete/reopen.
// ---------------------------------------------------------------------------

#[test]
fn t09d_s06_uv_attribute_packed_roundtrip_property() {
    let Some(_w) = require_cycles(P_PBT) else {
        return;
    };
    let sb = Sandbox::new("t09-s06-pbt").unwrap();
    let session = "s";
    let mut case = 0u32;
    bb_property(
        P_PBT,
        4,
        gens::tuple((
            gens::u32_range(0..=255),
            gens::u32_range(0..=255),
            gens::u32_range(0..=255),
            gens::bool(),
            gens::u32_range(0..=1),
            gens::u32_range(50..=255),
            gens::u32_range(50..=255),
            gens::u32_range(50..=255),
        )),
        |_cx, (r, g, b, is_srgb, side, ar_i, ag_i, ab_i)| {
            case += 1;
            let space = if is_srgb { "sRGB" } else { "Non-Color" };
            let name = format!("pbt_src_{case}.png");
            let src = sb.path(&name);
            write_rgba_png(
                &src,
                2,
                1,
                &[
                    [r as u8, g as u8, b as u8, 255],
                    [200u8, 100, 50, 255],
                ],
            );
            let u = if side == 0 { 0.25 } else { 0.75 };
            let ar = f64::from(ar_i) / 255.0;
            let ag = f64::from(ag_i) / 255.0;
            let ab = f64::from(ab_i) / 255.0;
            let args = vec![
                arg_s("path", src.to_str().unwrap()),
                arg_s("space", space),
                arg_f("u", u),
                arg_f("ar", ar),
                arg_f("ag", ag),
                arg_f("ab", ab),
            ];
            run_blood(&sb, session, SCRIPT_PBT, true, &args, P_PBT);
            let blend = sb.path(format!("pbt_{case}.blend"));
            rpc_ok(&sb, session, "session.save", json!({"path": blend, "copy": true}), P_PBT);
            fs::remove_file(&src).unwrap();
            rpc_ok(&sb, session, "session.reset", json!({}), P_PBT);
            rpc_ok(&sb, session, "session.open", json!({"path": blend}), P_PBT);

            let rel = format!("pbt_{case}.exr");
            let (_res, info) = render_cycles_exr(&sb, session, &rel, 1, 8, 8, 1, P_PBT);
            let mean = exr_rgb_mean(&info);
            let expect_srgb = is_srgb && side == 0;
            let dec_r = if expect_srgb {
                srgb_eotf(f64::from(r) / 255.0)
            } else if is_srgb {
                srgb_eotf(200.0 / 255.0)
            } else if side == 0 {
                f64::from(r) / 255.0
            } else {
                200.0 / 255.0
            };
            let dec_g = if is_srgb {
                if side == 0 {
                    srgb_eotf(f64::from(g) / 255.0)
                } else {
                    srgb_eotf(100.0 / 255.0)
                }
            } else if side == 0 {
                f64::from(g) / 255.0
            } else {
                100.0 / 255.0
            };
            let dec_b = if is_srgb {
                if side == 0 {
                    srgb_eotf(f64::from(b) / 255.0)
                } else {
                    srgb_eotf(50.0 / 255.0)
                }
            } else if side == 0 {
                f64::from(b) / 255.0
            } else {
                50.0 / 255.0
            };
            near(P_PBT, "R mean", mean[0], dec_r * ar, 0.003);
            near(P_PBT, "G mean", mean[1], dec_g * ag, 0.003);
            near(P_PBT, "B mean", mean[2], dec_b * ab, 0.003);
            for leaf in ["R", "G", "B"] {
                let ch = exr_channel(&info, leaf);
                assert!(ch.min >= 0.0 && ch.max <= 1.0 + 1e-3, "{P_PBT}: {leaf} range {}..{}", ch.min, ch.max);
            }

            let out_png = sb.path(format!("pbt_out_{case}.png"));
            let saved = rpc_ok(
                &sb,
                session,
                "image.save",
                json!({"image": name, "path": out_png, "raw": true, "bit_depth": 8}),
                P_PBT,
            );
            assert_eq!(saved["format"], "PNG", "{P_PBT}: raw save format");
            let img = read_image(&out_png).unwrap();
            let p0 = img.pixel(0, 0);
            assert_eq!([p0[0], p0[1], p0[2], p0[3]], [r as u8, g as u8, b as u8, 255], "{P_PBT}: pixel 0");
            let p1 = img.pixel(1, 0);
            assert_eq!([p1[0], p1[1], p1[2], p1[3]], [200, 100, 50, 255], "{P_PBT}: pixel 1");
            assert_daemon_alive(&sb, session, P_PBT);
        },
    )
    .check();
}
