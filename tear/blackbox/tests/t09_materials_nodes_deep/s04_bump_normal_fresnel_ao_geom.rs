//! T09 deep, track T09-35: optical verification of Bump, NormalMap,
//! Fresnel/LayerWeight, AmbientOcclusion, Geometry, TexCoord and Mapping.

use crate::common::{
    arg_b, arg_f, arg_i, arg_s, assert_exr_finite, exr_channel, run_blood, write_rgba_png,
};
use ba_tear_bb::oracles::{ExrInfo, read_exr};
use ba_tear_bb::{Sandbox, bb_property, require_cycles};
use std::f64::consts::FRAC_PI_2;
use tear_pbt::prelude::*;

const SCRIPT_BUMP: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let strength = baku.arg_f32("strength", 0.0)
    let distance = baku.arg_f32("distance", 0.05)
    let invert = baku.arg_bool("invert", false)
    let out = baku.arg_str("out", "out.exr")
    let g = s.graph("M")?
    let tc = g.tex_coord()?
    let sep = g.node("separate_xyz")?.input("vector", tc, "UV")?
    let bump = g.bump(strength, distance)?.flag("invert", invert)?.input("height", sep, "x")?
    let bsdf = g.bsdf().vec("base_color", [0.8, 0.8, 0.8])?.float("roughness", 1.0)?.input("normal", bump, "normal")?
    let _ = g.surface(bsdf, "BSDF")?
    let mat = s.find_material("M")?
    let _ = s.mesh("P", [-1.0, 0.0, -1.0, 1.0, 0.0, -1.0, 1.0, 0.0, 1.0, -1.0, 0.0, 1.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?.uv([0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0])?.mat(mat)?
    let _ = s.light(baku.sun(3.0, 0.05).at(2.0, -3.0, 2.0).look_at(0.0, 0.0, 0.0))?
    s.sky(0.0, 0.0, 0.0)?
    s.color_config(baku.ColorConfig { view_transform: "Standard" })?
    s.shot(baku.Shot { frame: 0u32, name: "cam", camera: baku.camera(50.0).at(0.0, -2.5, 0.0).look_at(0.0, 0.0, 0.0) })?
    s.render_exr(baku.Film { width: 24u32, height: 24u32, samples: 8u32, device: "CPU", engine: "CYCLES", denoise: false }, 0u32, baku.ExrOptions { passes: "beauty", denoise: false, transparent_film: false }, out)?
}
"#;

const SCRIPT_NMAP: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let use_map = baku.arg_bool("use_map", false)
    let map = baku.arg_str("map", "")
    let strength = baku.arg_f32("strength", 1.0)
    let out = baku.arg_str("out", "out.exr")
    let g = s.graph("M")?
    let img = g.image_tex(map, "Non-Color")?
    let nm = g.normal_map(strength, "tangent")?.input("color", img, "color")?
    let bsdf0 = g.bsdf().vec("base_color", [0.8, 0.8, 0.8])?.float("roughness", 1.0)?
    let bsdf = if use_map {
        bsdf0.input("normal", nm, "normal")?
    } else {
        bsdf0
    }
    let _ = g.surface(bsdf, "BSDF")?
    let mat = s.find_material("M")?
    let _ = s.mesh("P", [-1.0, 0.0, -1.0, 1.0, 0.0, -1.0, 1.0, 0.0, 1.0, -1.0, 0.0, 1.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?.uv([0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0])?.mat(mat)?
    let _ = s.light(baku.sun(3.0, 0.05).at(2.0, -3.0, 2.0).look_at(0.0, 0.0, 0.0))?
    s.sky(0.0, 0.0, 0.0)?
    s.color_config(baku.ColorConfig { view_transform: "Standard" })?
    s.shot(baku.Shot { frame: 0u32, name: "cam", camera: baku.camera(50.0).at(0.0, -2.5, 0.0).look_at(0.0, 0.0, 0.0) })?
    s.render_exr(baku.Film { width: 24u32, height: 24u32, samples: 8u32, device: "CPU", engine: "CYCLES", denoise: false }, 0u32, baku.ExrOptions { passes: "beauty", denoise: false, transparent_film: false }, out)?
}
"#;

const SCRIPT_FRESNEL: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let mode = baku.arg_i32("mode", 0i32)
    let ior = baku.arg_f32("ior", 1.45)
    let blend = baku.arg_f32("blend", 0.5)
    let link_normal = baku.arg_bool("link_normal", false)
    let out = baku.arg_str("out", "out.exr")
    let g = s.graph("M")?
    let nrm = g.node("combine_xyz")?.float("x", 0.0)?.float("y", 0.0)?.float("z", 1.0)?
    let fres = if link_normal {
        g.fresnel(ior)?.input("normal", nrm, "vector")?
    } else {
        g.fresnel(ior)?
    }
    let lw = g.layer_weight(blend)?
    let em0 = g.emission([1.0, 1.0, 1.0], 0.0)?
    let em = if mode == 0i32 {
        em0.input("strength", fres, "fac")?
    } else if mode == 1i32 {
        em0.input("strength", lw, "facing")?
    } else {
        em0.input("strength", lw, "fresnel")?
    }
    let _ = g.surface(em, "emission")?
    let mat = s.find_material("M")?
    let _ = s.sphere("S", 1.0, 32u32)?.mat(mat)?
    s.sky(0.0, 0.0, 0.0)?
    s.color_config(baku.ColorConfig { view_transform: "Standard" })?
    s.shot(baku.Shot { frame: 0u32, name: "cam", camera: baku.camera(50.0).at(0.0, 0.0, 4.0).look_at(0.0, 0.0, 0.0) })?
    s.render_exr(baku.Film { width: 32u32, height: 32u32, samples: 8u32, device: "CPU", engine: "CYCLES", denoise: false }, 0u32, baku.ExrOptions { passes: "beauty", denoise: false, transparent_film: false }, out)?
}
"#;

const SCRIPT_AO: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let has_ao = baku.arg_bool("has_ao", true)
    let corner = baku.arg_bool("corner", true)
    let distance = baku.arg_f32("distance", 0.5)
    let samples = baku.arg_i32("samples", 8i32)
    let out = baku.arg_str("out", "out.exr")
    let g = s.graph("M")?
    let mix0 = if has_ao {
        g.mix_color("mix", 0.0)?.input("fac", g.ao(distance, samples)?, "ao")?
    } else {
        g.mix_color("mix", 1.0)?
    }
    let mix = mix0.vec("a", [0.05, 0.05, 0.05])?.vec("b", [0.85, 0.85, 0.85])?
    let bsdf = g.bsdf().float("roughness", 1.0)?.input("base_color", mix, "result")?
    let _ = g.surface(bsdf, "BSDF")?
    let mat = s.find_material("M")?
    let _ = s.mesh("Floor", [-1.5, -1.5, 0.0, 1.5, -1.5, 0.0, 1.5, 1.5, 0.0, -1.5, 1.5, 0.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?.mat(mat)?
    if corner {
        let _ = s.mesh("Wall", [0.0, -1.5, 0.0, 0.0, 1.5, 0.0, 0.0, 1.5, 2.0, 0.0, -1.5, 2.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?.mat(mat)?
    }
    s.sky(0.6, 0.6, 0.6)?
    s.color_config(baku.ColorConfig { view_transform: "Standard" })?
    s.shot(baku.Shot { frame: 0u32, name: "cam", camera: baku.camera(35.0).at(1.6, -2.6, 1.4).look_at(0.0, 0.0, 0.4) })?
    s.render_exr(baku.Film { width: 32u32, height: 32u32, samples: 16u32, device: "CPU", engine: "CYCLES", denoise: false }, 0u32, baku.ExrOptions { passes: "beauty", denoise: false, transparent_film: false }, out)?
}
"#;

const SCRIPT_GEOM: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let mode = baku.arg_i32("mode", 0i32)
    let back_cam = baku.arg_bool("back_cam", false)
    let out = baku.arg_str("out", "out.exr")
    let g = s.graph("M")?
    let geo = g.geometry()?
    let mix = g.mix_color("mix", 0.0)?.input("fac", geo, "backfacing")?.vec("a", [0.0, 0.0, 0.0])?.vec("b", [1.0, 1.0, 1.0])?
    let em = if mode == 0i32 {
        g.emission([0.0, 0.0, 0.0], 1.0)?.input("color", geo, "position")?
    } else if mode == 1i32 {
        g.emission([0.0, 0.0, 0.0], 1.0)?.input("color", geo, "normal")?
    } else {
        g.emission([0.0, 0.0, 0.0], 1.0)?.input("color", mix, "result")?
    }
    let _ = g.surface(em, "emission")?
    let mat = s.find_material("M")?
    let _ = s.mesh("Q", [0.0, 0.1, 0.0, 0.0, 0.1, 1.0, 1.0, 0.1, 1.0, 1.0, 0.1, 0.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?.mat(mat)?
    let cam = if back_cam {
        baku.camera(35.0).at(0.5, -1.0, 0.5).look_at(0.5, 0.1, 0.5)
    } else {
        baku.camera(35.0).at(0.5, 1.2, 0.5).look_at(0.5, 0.1, 0.5)
    }
    s.sky(0.0, 0.0, 0.0)?
    s.color_config(baku.ColorConfig { view_transform: "Standard" })?
    s.shot(baku.Shot { frame: 0u32, name: "cam", camera: cam })?
    s.render_exr(baku.Film { width: 16u32, height: 16u32, samples: 1u32, device: "CPU", engine: "CYCLES", denoise: false }, 0u32, baku.ExrOptions { passes: "beauty", denoise: false, transparent_film: false }, out)?
}
"#;

const SCRIPT_TEX: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let coord = baku.arg_i32("coord", 0i32)
    let uv_repeat = baku.arg_f32("uv_repeat", 1.0)
    let scale_u = baku.arg_f32("scale_u", 1.0)
    let scale_v = baku.arg_f32("scale_v", 1.0)
    let loc_u = baku.arg_f32("loc_u", 0.0)
    let loc_v = baku.arg_f32("loc_v", 0.0)
    let rot_z = baku.arg_f32("rot_z", 0.0)
    let checker_scale = baku.arg_f32("checker_scale", 3.0)
    let out = baku.arg_str("out", "out.exr")
    let g = s.graph("M")?
    let tc = g.tex_coord()?
    let mp0 = g.mapping([loc_u, loc_v, 0.0], [0.0, 0.0, rot_z], [scale_u, scale_v, 1.0])?
    let mp = if coord == 0i32 {
        mp0.input("vector", tc, "UV")?
    } else if coord == 1i32 {
        mp0.input("vector", tc, "generated")?
    } else {
        mp0.input("vector", tc, "object")?
    }
    let chk = g.checker(checker_scale)?.vec("color1", [0.0, 0.0, 0.0])?.vec("color2", [1.0, 1.0, 1.0])?.input("vector", mp, "vector")?
    let em = g.emission([1.0, 1.0, 1.0], 1.0)?.input("color", chk, "color")?
    let _ = g.surface(em, "emission")?
    let mat = s.find_material("M")?
    let _ = s.mesh("P", [-1.0, 0.0, -1.0, 1.0, 0.0, -1.0, 1.0, 0.0, 1.0, -1.0, 0.0, 1.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?.uv([0.0, 0.0, uv_repeat, 0.0, uv_repeat, uv_repeat, 0.0, 0.0, uv_repeat, uv_repeat, 0.0, uv_repeat])?.mat(mat)?
    s.sky(0.0, 0.0, 0.0)?
    s.color_config(baku.ColorConfig { view_transform: "Standard" })?
    s.shot(baku.Shot { frame: 0u32, name: "cam", camera: baku.camera(50.0).at(0.0, -2.5, 0.0).look_at(0.0, 0.0, 0.0) })?
    s.render_exr(baku.Film { width: 32u32, height: 32u32, samples: 1u32, device: "CPU", engine: "CYCLES", denoise: false }, 0u32, baku.ExrOptions { passes: "beauty", denoise: false, transparent_film: false }, out)?
}
"#;

const TEX_CS: f64 = 3.0;

fn render_blood_exr(
    sb: &Sandbox,
    script: &str,
    mut args: Vec<(String, String)>,
    rel: &str,
    prop: &str,
) -> ExrInfo {
    let path = sb.path(rel);
    args.push(arg_s("out", &path.to_string_lossy()));
    let _result = run_blood(sb, "s", script, true, &args, prop);
    let info = read_exr(&path)
        .unwrap_or_else(|e| panic!("{prop}: read_exr {}: {e:#}", path.display()));
    assert_exr_finite(&info, prop);
    info
}

fn luma_of(info: &ExrInfo) -> Vec<f64> {
    let r = &exr_channel(info, "R").samples;
    let g = &exr_channel(info, "G").samples;
    let b = &exr_channel(info, "B").samples;
    let n = info.width * info.height;
    assert!(r.len() == n && g.len() == n && b.len() == n);
    (0..n)
        .map(|i| 0.2126 * f64::from(r[i]) + 0.7152 * f64::from(g[i]) + 0.0722 * f64::from(b[i]))
        .collect()
}

fn mean_f(values: &[f64]) -> f64 {
    assert!(!values.is_empty());
    values.iter().sum::<f64>() / values.len() as f64
}

fn std_f(values: &[f64]) -> f64 {
    let m = mean_f(values);
    (values.iter().map(|v| (v - m).powi(2)).sum::<f64>() / values.len() as f64).sqrt()
}

fn mean_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f64>() / a.len() as f64
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

fn corr(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let n = a.len() as f64;
    let ma = a.iter().sum::<f64>() / n;
    let mb = b.iter().sum::<f64>() / n;
    let mut cov = 0.0;
    let mut va = 0.0;
    let mut vb = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let dx = x - ma;
        let dy = y - mb;
        cov += dx * dy;
        va += dx * dx;
        vb += dy * dy;
    }
    if va <= 0.0 || vb <= 0.0 {
        return 0.0;
    }
    cov / (va.sqrt() * vb.sqrt())
}

fn roi_luma_mean(luma: &[f64], w: usize, x0: usize, y0: usize, x1: usize, y1: usize) -> f64 {
    let mut sum = 0.0;
    let mut count = 0usize;
    for y in y0..y1 {
        let row = &luma[y * w + x0..y * w + x1];
        sum += row.iter().sum::<f64>();
        count += row.len();
    }
    assert!(count > 0);
    sum / count as f64
}

fn half_means(luma: &[f64], w: usize, h: usize) -> (f64, f64) {
    let mid = w / 2;
    let left = roi_luma_mean(luma, w, 0, 0, mid, h);
    let right = roi_luma_mean(luma, w, mid, 0, w, h);
    (left, right)
}

fn sphere_rim_center(
    info: &ExrInfo,
    luma: &[f64],
    lens_mm: f64,
    dist: f64,
    radius: f64,
) -> (f64, f64, usize) {
    let w = info.width;
    let h = info.height;
    let half_fov_tan = 18.0 / lens_mm;
    let r_px = (radius / dist) / half_fov_tan * (w as f64 / 2.0);
    let cx = (w as f64 - 1.0) / 2.0;
    let cy = (h as f64 - 1.0) / 2.0;
    let mut center_sum = 0.0;
    let mut center_n = 0usize;
    let mut rim_sum = 0.0;
    let mut rim_n = 0usize;
    let mut covered = 0usize;
    for (idx, &val) in luma.iter().enumerate() {
        let x = (idx % w) as f64;
        let y = (idx / w) as f64;
        let d = ((x - cx).powi(2) + (y - cy).powi(2)).sqrt();
        if d < 0.40 * r_px {
            center_sum += val;
            center_n += 1;
        }
        if d > 0.78 * r_px && d < 0.95 * r_px {
            rim_sum += val;
            rim_n += 1;
        }
        if val > 1e-4 {
            covered += 1;
        }
    }
    assert!(center_n > 0 && rim_n > 0);
    (
        center_sum / center_n as f64,
        rim_sum / rim_n as f64,
        covered,
    )
}

fn bump_render(
    sb: &Sandbox,
    strength: f64,
    distance: f64,
    invert: bool,
    rel: &str,
    prop: &str,
) -> Vec<f64> {
    let args = vec![
        arg_f("strength", strength),
        arg_f("distance", distance),
        arg_b("invert", invert),
    ];
    let info = render_blood_exr(sb, SCRIPT_BUMP, args, rel, prop);
    assert_eq!((info.width, info.height), (24, 24), "{prop}: bump EXR dims");
    luma_of(&info)
}

fn nmap_render(
    sb: &Sandbox,
    map: &str,
    strength: f64,
    use_map: bool,
    rel: &str,
    prop: &str,
) -> Vec<f64> {
    let args = vec![
        arg_s("map", map),
        arg_f("strength", strength),
        arg_b("use_map", use_map),
    ];
    let info = render_blood_exr(sb, SCRIPT_NMAP, args, rel, prop);
    assert_eq!(
        (info.width, info.height),
        (24, 24),
        "{prop}: normal map EXR dims"
    );
    luma_of(&info)
}

fn fresnel_render(
    sb: &Sandbox,
    mode: i32,
    ior: f64,
    blend: f64,
    link_normal: bool,
    rel: &str,
    prop: &str,
) -> ExrInfo {
    let args = vec![
        arg_i("mode", mode),
        arg_f("ior", ior),
        arg_f("blend", blend),
        arg_b("link_normal", link_normal),
    ];
    let info = render_blood_exr(sb, SCRIPT_FRESNEL, args, rel, prop);
    assert_eq!(
        (info.width, info.height),
        (32, 32),
        "{prop}: fresnel EXR dims"
    );
    info
}

fn ao_render(
    sb: &Sandbox,
    has_ao: bool,
    corner: bool,
    distance: f64,
    rel: &str,
    prop: &str,
) -> Vec<f64> {
    let args = vec![
        arg_b("has_ao", has_ao),
        arg_b("corner", corner),
        arg_f("distance", distance),
        arg_i("samples", 8),
    ];
    let info = render_blood_exr(sb, SCRIPT_AO, args, rel, prop);
    assert_eq!((info.width, info.height), (32, 32), "{prop}: AO EXR dims");
    luma_of(&info)
}

fn geom_render(
    sb: &Sandbox,
    mode: i32,
    back_cam: bool,
    rel: &str,
    prop: &str,
) -> ExrInfo {
    let args = vec![arg_i("mode", mode), arg_b("back_cam", back_cam)];
    let info = render_blood_exr(sb, SCRIPT_GEOM, args, rel, prop);
    assert_eq!(
        (info.width, info.height),
        (16, 16),
        "{prop}: geometry EXR dims"
    );
    info
}

fn transitions_h(luma: &[f64], w: usize, h: usize) -> usize {
    let mut total = 0usize;
    for row in luma.chunks_exact(w).take(h) {
        for pair in row.windows(2) {
            if (pair[1] - pair[0]).abs() > 0.5 {
                total += 1;
            }
        }
    }
    total
}

fn transitions_v(luma: &[f64], w: usize, h: usize) -> usize {
    let mut total = 0usize;
    for col in 0..w {
        let mut prev: Option<f64> = None;
        for val in (0..h).map(|r| luma[r * w + col]) {
            if let Some(p) = prev
                && (val - p).abs() > 0.5
            {
                total += 1;
            }
            prev = Some(val);
        }
    }
    total
}

fn within_rel(a: usize, b: usize, rel: f64) -> bool {
    let hi = a.max(b) as f64;
    let lo = a.min(b) as f64;
    hi <= lo * (1.0 + rel) + 1.0
}

fn write_map(sb: &Sandbox, rel: &str, left: [u8; 4], right: [u8; 4]) -> String {
    let mut pixels = Vec::with_capacity(16);
    for _y in 0..4 {
        for x in 0..4 {
            pixels.push(if x < 2 { left } else { right });
        }
    }
    let path = sb.path(rel);
    write_rgba_png(&path, 4, 4, &pixels);
    path.to_string_lossy().into_owned()
}

#[derive(Clone)]
struct TexCfg {
    coord: i32,
    uv_repeat: f64,
    scale_u: f64,
    scale_v: f64,
    loc_u: f64,
    loc_v: f64,
    rot_z: f64,
}

impl TexCfg {
    fn base(coord: i32) -> Self {
        Self {
            coord,
            uv_repeat: 1.0,
            scale_u: 1.0,
            scale_v: 1.0,
            loc_u: 0.0,
            loc_v: 0.0,
            rot_z: 0.0,
        }
    }
}

fn tex_render(sb: &Sandbox, cfg: &TexCfg, rel: &str, prop: &str) -> Vec<f64> {
    let args = vec![
        arg_i("coord", cfg.coord),
        arg_f("uv_repeat", cfg.uv_repeat),
        arg_f("scale_u", cfg.scale_u),
        arg_f("scale_v", cfg.scale_v),
        arg_f("loc_u", cfg.loc_u),
        arg_f("loc_v", cfg.loc_v),
        arg_f("rot_z", cfg.rot_z),
        arg_f("checker_scale", TEX_CS),
    ];
    let info = render_blood_exr(sb, SCRIPT_TEX, args, rel, prop);
    assert_eq!(
        (info.width, info.height),
        (32, 32),
        "{prop}: texcoord EXR dims"
    );
    luma_of(&info)
}

#[test]
fn t09d_s04_bump_strength_distance_invert_monotonic() {
    const PROP: &str = "P-BB-09D-S04-1";
    let Some(_w) = require_cycles(PROP) else {
        return;
    };
    let sb = Sandbox::new("t09-s04-bump").expect("sandbox");

    let flat = bump_render(&sb, 0.0, 0.25, false, "b_flat.exr", PROP);
    let s025 = bump_render(&sb, 0.25, 0.25, false, "b_s025.exr", PROP);
    let s100 = bump_render(&sb, 1.0, 0.25, false, "b_s100.exr", PROP);
    let d_lo = bump_render(&sb, 1.0, 0.10, false, "b_d002.exr", PROP);
    let d_hi = bump_render(&sb, 1.0, 0.50, false, "b_d010.exr", PROP);
    let inv = bump_render(&sb, 1.0, 0.25, true, "b_inv.exr", PROP);

    let flat_mean = mean_f(&flat);
    let flat_std = std_f(&flat);
    assert!(
        flat_mean > 0.05,
        "{PROP}: flat plane must be lit, mean={flat_mean:.4}"
    );
    assert!(
        flat_std / flat_mean < 0.08,
        "{PROP}: flat plane should be spatially uniform, std={flat_std:.4} mean={flat_mean:.4}"
    );

    let d025 = mean_abs_diff(&flat, &s025);
    let d100 = mean_abs_diff(&flat, &s100);
    let d_lo_v = mean_abs_diff(&flat, &d_lo);
    let d_hi_v = mean_abs_diff(&flat, &d_hi);
    let dinv = mean_abs_diff(&flat, &inv);
    assert!(
        d025 > 0.002 && d100 > 0.01,
        "{PROP}: bump must perturb shading, d025={d025:.4} d100={d100:.4}"
    );
    assert!(
        d100 > d025 * 1.8,
        "{PROP}: shading deviation must grow with strength, d100={d100:.4} d025={d025:.4}"
    );
    assert!(
        d_hi_v > d100 * 1.05 && d100 > d_lo_v * 1.5,
        "{PROP}: shading deviation must grow with distance, d_lo={d_lo_v:.4} d100={d100:.4} d_hi={d_hi_v:.4}"
    );

    let pos_dev: Vec<f64> = s100.iter().zip(&flat).map(|(a, b)| a - b).collect();
    let inv_dev: Vec<f64> = inv.iter().zip(&flat).map(|(a, b)| a - b).collect();
    let c = corr(&pos_dev, &inv_dev);
    assert!(
        dinv > 0.01,
        "{PROP}: inverted bump must also perturb shading, dinv={dinv:.4}"
    );
    assert!(
        c < -0.5,
        "{PROP}: bump invert must flip the shading gradient, correlation={c:.3}"
    );
}

#[test]
fn t09d_s04_normal_map_neutral_vs_tilted_shifts_shading() {
    const PROP: &str = "P-BB-09D-S04-2";
    let Some(_w) = require_cycles(PROP) else {
        return;
    };
    let sb = Sandbox::new("t09-s04-nmap").expect("sandbox");
    let neutral = write_map(&sb, "neutral.png", [128, 128, 255, 255], [128, 128, 255, 255]);
    let tilted = write_map(&sb, "tilted.png", [64, 128, 204, 255], [204, 128, 204, 255]);

    let flat = nmap_render(&sb, &neutral, 1.0, false, "n_flat.exr", PROP);
    let neu = nmap_render(&sb, &neutral, 1.0, true, "n_neu.exr", PROP);
    let tilt = nmap_render(&sb, &tilted, 1.0, true, "n_tilt.exr", PROP);
    let tilt0 = nmap_render(&sb, &tilted, 0.0, true, "n_tilt0.exr", PROP);

    let d_neu = mean_abs_diff(&flat, &neu);
    let mean_delta = (mean_f(&neu) - mean_f(&flat)).abs();
    assert!(
        d_neu < 0.02 && mean_delta < 0.015,
        "{PROP}: neutral tangent-space normal [0.5,0.5,1] must match flat, d={d_neu:.4} mean_delta={mean_delta:.4}"
    );

    let d_tilt = mean_abs_diff(&flat, &tilt);
    assert!(
        d_tilt > 0.03,
        "{PROP}: tilted normal map must shift shading, d={d_tilt:.4}"
    );
    let (fl, fr) = half_means(&flat, 24, 24);
    let (nl, nr) = half_means(&neu, 24, 24);
    let (tl, tr) = half_means(&tilt, 24, 24);
    assert!(
        (fr / fl - 1.0).abs() < 0.10,
        "{PROP}: flat render left/right halves should match, left={fl:.4} right={fr:.4}"
    );
    assert!(
        (nr / nl - 1.0).abs() < 0.10,
        "{PROP}: neutral render left/right halves should match, left={nl:.4} right={nr:.4}"
    );
    assert!(
        tr > tl * 1.15,
        "{PROP}: tilted map (+X on right half, -X on left half) must brighten the +X light side, left={tl:.4} right={tr:.4}"
    );

    let d_tilt0 = mean_abs_diff(&flat, &tilt0);
    assert!(
        d_tilt0 < 0.02,
        "{PROP}: normal map strength 0 must match flat, d={d_tilt0:.4}"
    );
}

#[test]
fn t09d_s04_fresnel_and_layer_weight_rim_brightness_sphere() {
    const PROP: &str = "P-BB-09D-S04-3";
    let Some(_w) = require_cycles(PROP) else {
        return;
    };
    let sb = Sandbox::new("t09-s04-fres").expect("sandbox");

    let i110 = fresnel_render(&sb, 0, 1.1, 0.5, false, "f_110.exr", PROP);
    let i145 = fresnel_render(&sb, 0, 1.45, 0.5, false, "f_145.exr", PROP);
    let i200 = fresnel_render(&sb, 0, 2.0, 0.5, false, "f_200.exr", PROP);
    let l110 = luma_of(&i110);
    let l145 = luma_of(&i145);
    let l200 = luma_of(&i200);

    let (c145, a145, cov145) = sphere_rim_center(&i145, &l145, 50.0, 4.0, 1.0);
    assert!(
        cov145 * 5 > i145.width * i145.height,
        "{PROP}: sphere silhouette must cover > 20% pixels, covered={cov145}"
    );
    assert!(
        c145 > 0.0 && a145 > c145 * 1.5,
        "{PROP}: Fresnel IOR 1.45 rim must exceed 1.5x center, center={c145:.4} rim={a145:.4}"
    );

    let m110 = mean_f(&l110);
    let m145 = mean_f(&l145);
    let m200 = mean_f(&l200);
    assert!(
        m200 > m145 * 1.05 && m145 > m110 * 1.05,
        "{PROP}: Fresnel mean radiance must grow with IOR, m110={m110:.5} m145={m145:.5} m200={m200:.5}"
    );

    let facing = fresnel_render(&sb, 1, 1.45, 0.5, false, "f_facing.exr", PROP);
    let lw_fresnel = fresnel_render(&sb, 2, 1.45, 0.5, false, "f_lwf.exr", PROP);
    for (name, info) in [("facing", &facing), ("fresnel", &lw_fresnel)] {
        let l = luma_of(info);
        let (c, a, cov) = sphere_rim_center(info, &l, 50.0, 4.0, 1.0);
        assert!(
            cov * 5 > info.width * info.height,
            "{PROP}: LayerWeight {name} sphere coverage too small, covered={cov}"
        );
        assert!(
            a > 0.01 && a > c * 1.3,
            "{PROP}: LayerWeight blend 0.5 ({name}) rim must exceed 1.3x center, center={c:.4} rim={a:.4}"
        );
    }
}

#[test]
fn t09d_s04_ambient_occlusion_concave_corner_and_distance() {
    const PROP: &str = "P-BB-09D-S04-4";
    let Some(_w) = require_cycles(PROP) else {
        return;
    };
    let sb = Sandbox::new("t09-s04-ao").expect("sandbox");

    let no_ao = ao_render(&sb, false, true, 0.5, "ao_none.exr", PROP);
    let d005 = ao_render(&sb, true, true, 0.05, "ao_d005.exr", PROP);
    let d050 = ao_render(&sb, true, true, 0.5, "ao_d050.exr", PROP);
    let d150 = ao_render(&sb, true, true, 1.5, "ao_d150.exr", PROP);
    let flat_ao = ao_render(&sb, true, false, 0.5, "ao_flat_ao.exr", PROP);
    let flat_no = ao_render(&sb, false, false, 0.5, "ao_flat_no.exr", PROP);

    assert!(
        mean_f(&no_ao) > 0.03,
        "{PROP}: corner scene without AO must be visibly lit, mean={:.4}",
        mean_f(&no_ao)
    );

    let dd005 = mean_abs_diff(&no_ao, &d005);
    let dd050 = mean_abs_diff(&no_ao, &d050);
    let dd150 = mean_abs_diff(&no_ao, &d150);
    assert!(
        dd050 > 0.01,
        "{PROP}: AO must darken the concave corner, mean_diff={dd050:.4}"
    );
    assert!(
        max_abs_diff(&no_ao, &d050) > 0.08,
        "{PROP}: AO must strongly darken crease pixels, max_diff={:.4}",
        max_abs_diff(&no_ao, &d050)
    );
    assert!(
        dd050 > dd005 * 1.5,
        "{PROP}: larger AO distance must occlude more than tiny distance, d0.05={dd005:.4} d0.5={dd050:.4}"
    );
    assert!(
        dd150 > dd050 * 1.03,
        "{PROP}: AO darkening must grow from distance 0.5 to 1.5, d0.5={dd050:.4} d1.5={dd150:.4}"
    );

    let flat_diff = mean_abs_diff(&flat_ao, &flat_no);
    assert!(
        flat_diff < 0.02,
        "{PROP}: open flat plane must not self-occlude under AO, mean_diff={flat_diff:.4}"
    );
    assert!(
        (mean_f(&flat_ao) / mean_f(&flat_no) - 1.0).abs() < 0.03,
        "{PROP}: flat AO mean must match no-AO mean"
    );
}

#[test]
fn t09d_s04_geometry_position_normal_backfacing_exr_readback() {
    const PROP: &str = "P-BB-09D-S04-5";
    let Some(_w) = require_cycles(PROP) else {
        return;
    };
    let sb = Sandbox::new("t09-s04-geom").expect("sandbox");

    // Position: quad at y=0.1 spanning x,z in [0,1]; emission color = world position.
    let pos = geom_render(&sb, 0, false, "g_pos.exr", PROP);
    let r = &exr_channel(&pos, "R").samples;
    let g = &exr_channel(&pos, "G").samples;
    let b = &exr_channel(&pos, "B").samples;
    let w = pos.width;
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let mut rs = Vec::new();
    let mut gs = Vec::new();
    let mut bs = Vec::new();
    for (idx, ((&rv, &gv), &bv)) in r.iter().zip(g.iter()).zip(b.iter()).enumerate() {
        if f64::from(gv) > 0.02 {
            xs.push((idx % w) as f64);
            ys.push((idx / w) as f64);
            rs.push(f64::from(rv));
            gs.push(f64::from(gv));
            bs.push(f64::from(bv));
        }
    }
    assert!(
        rs.len() >= 100,
        "{PROP}: position quad must cover enough pixels, got {}",
        rs.len()
    );
    let r_mean = mean_f(&rs);
    let g_mean = mean_f(&gs);
    let b_mean = mean_f(&bs);
    assert!(
        (r_mean - 0.5).abs() < 0.06,
        "{PROP}: Geometry Position X mean should be ~0.5, got {r_mean:.4}"
    );
    assert!(
        (g_mean - 0.1).abs() < 0.01,
        "{PROP}: Geometry Position Y (offset plane) should be ~0.1, got {g_mean:.4}"
    );
    assert!(
        (b_mean - 0.5).abs() < 0.06,
        "{PROP}: Geometry Position Z mean should be ~0.5, got {b_mean:.4}"
    );
    let cx_r = corr(&rs, &xs);
    let cy_b = corr(&bs, &ys);
    let cy_r = corr(&rs, &ys);
    let cx_b = corr(&bs, &xs);
    assert!(
        cx_r.abs() > 0.75 && cy_b.abs() > 0.75,
        "{PROP}: Position X must vary with image column and Z with image row, corr_x={cx_r:.3} corr_z={cy_b:.3}"
    );
    assert!(
        cy_r.abs() < 0.35 && cx_b.abs() < 0.35,
        "{PROP}: Position channels must be axis-aligned, cross_x={cy_r:.3} cross_z={cx_b:.3}"
    );

    // Normal: front face of quad faces +Y; emission color = world normal.
    let nrm = geom_render(&sb, 1, false, "g_nrm.exr", PROP);
    let rn = &exr_channel(&nrm, "R").samples;
    let gn = &exr_channel(&nrm, "G").samples;
    let bn = &exr_channel(&nrm, "B").samples;
    let mut rns = Vec::new();
    let mut gns = Vec::new();
    let mut bns = Vec::new();
    for ((&rv, &gv), &bv) in rn.iter().zip(gn.iter()).zip(bn.iter()) {
        if f64::from(gv) > 0.1 {
            rns.push(f64::from(rv));
            gns.push(f64::from(gv));
            bns.push(f64::from(bv));
        }
    }
    assert!(
        rns.len() >= 100,
        "{PROP}: normal quad must cover enough pixels, got {}",
        rns.len()
    );
    assert!(
        mean_f(&rns).abs() < 0.03
            && (mean_f(&gns) - 1.0).abs() < 0.03
            && mean_f(&bns).abs() < 0.03,
        "{PROP}: Geometry Normal should read (0,1,0), got ({:.3},{:.3},{:.3})",
        mean_f(&rns),
        mean_f(&gns),
        mean_f(&bns)
    );
    assert!(
        std_f(&rns) < 0.03 && std_f(&gns) < 0.03 && std_f(&bns) < 0.03,
        "{PROP}: Geometry Normal must be spatially constant on the flat quad"
    );

    // Backfacing: front view -> 0, back view -> 1.
    let front = geom_render(&sb, 2, false, "g_bf0.exr", PROP);
    let lf = luma_of(&front);
    let max_front = lf.iter().copied().fold(0.0_f64, f64::max);
    assert!(
        max_front < 0.02,
        "{PROP}: front face Backfacing must be 0, max luma={max_front:.4}"
    );
    let back = geom_render(&sb, 2, true, "g_bf1.exr", PROP);
    let lb = luma_of(&back);
    let masked: Vec<f64> = lb.iter().copied().filter(|&v| v > 0.5).collect();
    assert!(
        masked.len() >= 100,
        "{PROP}: back view Backfacing quad must cover enough pixels, got {}",
        masked.len()
    );
    let back_mean = mean_f(&masked);
    assert!(
        back_mean > 0.95,
        "{PROP}: back face Backfacing must be 1, masked mean={back_mean:.4}"
    );
}

#[test]
fn t09d_s04_texcoord_mapping_checker_property() {
    const PROP: &str = "P-BB-09D-S04-6";
    let Some(_w) = require_cycles(PROP) else {
        return;
    };
    let sb = Sandbox::new("t09-s04-tex").expect("sandbox");

    bb_property(
        PROP,
        4,
        gens::tuple((
            gens::i32_range(0..=2),
            gens::i32_range(1..=2),
            gens::i32_range(1..=2),
        )),
        |_cx, val| {
            let (cm, sm, ur) = val;
            let base_cfg = TexCfg {
                coord: cm,
                uv_repeat: f64::from(ur),
                scale_u: f64::from(sm),
                scale_v: f64::from(sm),
                ..TexCfg::base(cm)
            };
            let l_base = tex_render(&sb, &base_cfg, "p_base.exr", PROP);
            let mut cfg_half = base_cfg.clone();
            cfg_half.loc_u = 1.0 / TEX_CS;
            let l_half = tex_render(&sb, &cfg_half, "p_half.exr", PROP);
            let mut cfg_period = base_cfg.clone();
            cfg_period.loc_u = 2.0 / TEX_CS;
            let l_period = tex_render(&sb, &cfg_period, "p_period.exr", PROP);
            let mut cfg_wide = base_cfg.clone();
            cfg_wide.scale_u = f64::from(sm) * 2.0;
            let l_wide = tex_render(&sb, &cfg_wide, "p_wide.exr", PROP);

            let m = mean_f(&l_base);
            assert!(
                m > 0.33 && m < 0.67,
                "{PROP}: equal black/white checker mean should be ~0.5, got {m:.3} (coord={cm}, uv_repeat={ur}, scale={sm})"
            );
            let d_half = mean_abs_diff(&l_base, &l_half);
            assert!(
                d_half > 0.5,
                "{PROP}: half-period location shift must invert the checker, mean_diff={d_half:.3} (coord={cm}, uv_repeat={ur}, scale={sm})"
            );
            let d_period = mean_abs_diff(&l_base, &l_period);
            assert!(
                d_period < 0.05,
                "{PROP}: full-period location shift must preserve the checker, mean_diff={d_period:.3} (coord={cm}, uv_repeat={ur}, scale={sm})"
            );
            let h0 = transitions_h(&l_base, 32, 32);
            let hw = transitions_h(&l_wide, 32, 32);
            let v0 = transitions_v(&l_base, 32, 32);
            let vw = transitions_v(&l_wide, 32, 32);
            assert!(h0 >= 32, "{PROP}: base transitions too small, h0={h0}");
            assert!(
                hw as f64 >= h0 as f64 * 1.5,
                "{PROP}: doubling Mapping scale_u must grow horizontal transitions, h0={h0} hw={hw} (coord={cm}, uv_repeat={ur}, scale={sm})"
            );
            assert!(
                within_rel(vw, v0, 0.25),
                "{PROP}: doubling Mapping scale_u must keep vertical transitions, v0={v0} vw={vw} (coord={cm}, uv_repeat={ur}, scale={sm})"
            );
        },
    )
    .check();

    // Deterministic TexCoord/Mapping orientation, repeat and object-space checks.
    let base_uv = tex_render(&sb, &TexCfg::base(0), "d_uv1.exr", PROP);
    let gen1 = tex_render(&sb, &TexCfg::base(1), "d_gen1.exr", PROP);
    let mut gen2_cfg = TexCfg::base(1);
    gen2_cfg.uv_repeat = 2.0;
    let gen2 = tex_render(&sb, &gen2_cfg, "d_gen2.exr", PROP);
    let mut uv2_cfg = TexCfg::base(0);
    uv2_cfg.uv_repeat = 2.0;
    let uv2 = tex_render(&sb, &uv2_cfg, "d_uv2.exr", PROP);
    let obj1 = tex_render(&sb, &TexCfg::base(2), "d_obj1.exr", PROP);
    let mut rot_cfg = TexCfg::base(0);
    rot_cfg.rot_z = FRAC_PI_2;
    let rot90 = tex_render(&sb, &rot_cfg, "d_rot.exr", PROP);

    let h_uv1 = transitions_h(&base_uv, 32, 32);
    let v_uv1 = transitions_v(&base_uv, 32, 32);
    let h_gen1 = transitions_h(&gen1, 32, 32);
    let v_gen1 = transitions_v(&gen1, 32, 32);
    let h_gen2 = transitions_h(&gen2, 32, 32);
    let v_gen2 = transitions_v(&gen2, 32, 32);
    let h_uv2 = transitions_h(&uv2, 32, 32);
    let h_obj1 = transitions_h(&obj1, 32, 32);
    let h_rot = transitions_h(&rot90, 32, 32);
    let v_rot = transitions_v(&rot90, 32, 32);

    assert!(
        within_rel(h_uv1, h_gen1, 0.25) && within_rel(v_uv1, v_gen1, 0.25),
        "{PROP}: UV 0..1 and Generated 0..1 must produce equal checker counts, uv=({h_uv1},{v_uv1}) gen=({h_gen1},{v_gen1})"
    );
    assert!(
        within_rel(h_gen2, h_gen1, 0.15) && within_rel(v_gen2, v_gen1, 0.15),
        "{PROP}: Generated coordinate must ignore UV repeat, gen1=({h_gen1},{v_gen1}) gen2=({h_gen2},{v_gen2})"
    );
    assert!(
        h_uv2 as f64 > h_uv1 as f64 * 1.7,
        "{PROP}: UV repeat 2 must double horizontal checker transitions, h_uv1={h_uv1} h_uv2={h_uv2}"
    );
    assert!(
        h_obj1 as f64 > h_gen1 as f64 * 1.6 && (h_obj1 as f64) < h_gen1 as f64 * 2.6,
        "{PROP}: Object coordinate spans 2 units vs Generated 1 unit, h_obj1={h_obj1} h_gen1={h_gen1}"
    );
    assert!(
        within_rel(h_rot, v_uv1, 0.30) && within_rel(v_rot, h_uv1, 0.30),
        "{PROP}: 90-degree Mapping rotation must swap horizontal/vertical transitions, rot=({h_rot},{v_rot}) base=({h_uv1},{v_uv1})"
    );
}

/// Isolated check for open PR #725: linking the Normal inlet of Fresnel.
/// A constant world normal (0,0,1) faces the camera on the whole visible disk, so
/// Fresnel must become nearly uniform at F0(IOR 1.45) ~= 0.0337 instead of
/// grazing-bright. Suspected real bug if the linked normal is ignored.
#[test]
#[ignore = "known-bug: native/ba-cycles-worker/shader.cpp:392 (tracked in PR #725) — linking Fresnel Normal inlet fails live Cycles worker build with incompatible shader sockets"]
fn t09d_s04_fresnel_linked_normal_parity_suspected() {
    const PROP: &str = "P-BB-09D-S04-7";
    let Some(_w) = require_cycles(PROP) else {
        return;
    };
    let sb = Sandbox::new("t09-s04-fresbug").expect("sandbox");

    let unlinked = fresnel_render(&sb, 0, 1.45, 0.5, false, "fb_unlinked.exr", PROP);
    let linked = fresnel_render(&sb, 0, 1.45, 0.5, true, "fb_linked.exr", PROP);
    let lu = luma_of(&unlinked);
    let ll = luma_of(&linked);
    let (cu, au, _) = sphere_rim_center(&unlinked, &lu, 50.0, 4.0, 1.0);
    let (cl, al, _) = sphere_rim_center(&linked, &ll, 50.0, 4.0, 1.0);
    assert!(
        cu > 0.0 && au > cu * 1.5,
        "{PROP}: unlinked Fresnel sanity rim/center, center={cu:.4} rim={au:.4}"
    );
    assert!(
        al > 0.0,
        "{PROP}: linked-normal Fresnel render is black, rim={al:.4}"
    );
    let ratio = al / cl.max(1e-9);
    assert!(
        ratio < 1.15,
        "{PROP}: Fresnel with linked constant Normal (0,0,1) must be nearly uniform, rim/center={ratio:.3} (center={cl:.4} rim={al:.4}); linked Normal inlet appears ignored"
    );
    assert!(
        mean_f(&ll) < mean_f(&lu) * 0.6,
        "{PROP}: linked-normal Fresnel mean must drop well below grazing-bright unlinked mean, linked={:.5} unlinked={:.5}",
        mean_f(&ll),
        mean_f(&lu)
    );
}
