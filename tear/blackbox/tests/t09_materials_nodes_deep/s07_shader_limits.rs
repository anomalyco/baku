//! Deep black-box diagnostics for Cycles' 64-closure and 255-SVM-stack
//! shader limits (`P-BB-09D-S07-1` .. `P-BB-09D-S07-7`).
//!
//! Complements the wave-1 coverage of the general closure/stack warning paths
//! by exercising exact boundaries, multi-offender ordering, dead/unassigned
//! and hidden material suppression, strict warning semantics, program.run,
//! Principled multi-closure parameters across save/reopen, mixed-node PBT,
//! and the isolated unused-slot co-offender behaviour.

use crate::common::{arg_s, arg_u, render_cycles_png, rpc_ok, run_blood};
use ba_tear_bb::oracles::read_image;
use ba_tear_bb::{Sandbox, bb_property, require_cycles};
use serde_json::{Value, json};
use std::fs;
use tear_pbt::prelude::*;

fn shader_warnings(result: &Value) -> Vec<String> {
    result["warnings"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .filter(|w| w.contains("Cycles' shader"))
        .map(str::to_owned)
        .collect()
}

const SCRIPT_CLOSURE_BOUNDARY: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let mode = baku.arg_str("mode", "add64")
    let count = if mode == "add64" || mode == "mix64" { 64u32 } else { 65u32 }
    let use_add = mode == "add64" || mode == "add65"
    let name = if use_add { "Add Boundary" } else { "Mix Boundary" }
    s.sky(1.0, 1.0, 1.0)?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, 0.0, 8.0).look_at(0.0, 0.0, 0.0) })?
    s.frame(0u32)?
    let g = s.graph(name)?
    let first = g.node("diffuse_bsdf")?.vec("color", [0.6, 0.4, 0.2])?
    let shader = first
    let outlet = "BSDF"
    let i = 1u32
    while i < count {
        let next = g.node("diffuse_bsdf")?.vec("color", [0.3, 0.5, 0.7])?
        let merged = if use_add {
            g.add_shader()?.input("closure1", shader, outlet)?.input("closure2", next, "BSDF")?
        } else {
            g.mix_shader(0.5)?.input("closure1", shader, outlet)?.input("closure2", next, "BSDF")?
        }
        shader = merged
        outlet = "closure"
        i = i + 1u32
    }
    let _ = g.surface(shader, outlet)?
    let _ = s.mesh("Boundary Tile", [-1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 1.0, 0.0, -1.0, 1.0, 0.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?.mat(g.mat)?
}
"#;

/// P-BB-09D-S07-1: exact 64 vs 65 closure boundary and identical counting for
/// Add Shader and Mix Shader chains of single-closure Diffuse BSDF nodes.
#[test]
fn t09d_s07_closure_exact_64_boundary_add_mix_shader() {
    let prop = "P-BB-09D-S07-1";
    let Some(_worker) = require_cycles(prop) else {
        return;
    };
    let sb = Sandbox::new("t09-s07-1").unwrap();
    let modes = ["add64", "add65", "mix64", "mix65"];
    for mode in modes {
        run_blood(
            &sb,
            "s",
            SCRIPT_CLOSURE_BOUNDARY,
            true,
            &[arg_s("mode", mode)],
            prop,
        );
        let rel = format!("closure_{mode}.png");
        let (res, img) = render_cycles_png(&sb, "s", &rel, 0, 32, 8, 1, prop);
        let warnings = shader_warnings(&res);
        assert_eq!(img.width, 32, "{prop}: {mode} width");
        assert_eq!(img.height, 8, "{prop}: {mode} height");
        assert!(
            img.mean_luma > 0.0,
            "{prop}: {mode} rendered black: mean_luma={}",
            img.mean_luma
        );
        if mode.ends_with("64") {
            assert!(
                warnings.is_empty(),
                "{prop}: {mode} must fit 64 closures: {warnings:?}"
            );
            continue;
        }
        assert_eq!(warnings.len(), 1, "{prop}: {mode} warning count: {warnings:?}");
        let name = if mode.starts_with("add") {
            "Add Boundary"
        } else {
            "Mix Boundary"
        };
        let prefix = format!(
            "Material '{name}' exceeds Cycles' shader closure limit (65 > 64 closures):"
        );
        assert!(
            warnings[0].starts_with(&prefix),
            "{prop}: {mode} prefix mismatch: {}",
            warnings[0]
        );
        assert!(
            warnings[0].contains("Fix:"),
            "{prop}: {mode} missing fix hint: {}",
            warnings[0]
        );
    }
}

const SCRIPT_MULTI_DESC: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let op = baku.arg_str("op", "setup")
    if op == "setup" {
        s.sky(1.0, 1.0, 1.0)?
        let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, 0.0, 8.0).look_at(0.0, 0.0, 0.0) })?
        s.frame(0u32)?
        let clean = s.graph("Clean")?
        let _ = s.mesh("Clean Tile", [-2.9, -1.0, 0.0, -0.9, -1.0, 0.0, -0.9, 1.0, 0.0, -2.9, 1.0, 0.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?.mat(clean.mat)?
        let big = s.graph("Big")?
        let bfirst = big.bsdf()
        let bshader = bfirst
        let bout = "BSDF"
        let i = 1u32
        while i < 8u32 {
            let layer = big.principled()?
            let mix = big.mix_shader(0.5)?.input("closure1", bshader, bout)?.input("closure2", layer, "BSDF")?
            bshader = mix
            bout = "closure"
            i = i + 1u32
        }
        let _ = big.surface(bshader, bout)?
        let _ = s.mesh("Big Tile", [-1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 1.0, 0.0, -1.0, 1.0, 0.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?.mat(big.mat)?
        let small = s.graph("Small")?
        let sfirst = small.bsdf()
        let sshader = sfirst
        let sout = "BSDF"
        let j = 1u32
        while j < 6u32 {
            let layer = small.principled()?
            let mix = small.mix_shader(0.5)?.input("closure1", sshader, sout)?.input("closure2", layer, "BSDF")?
            sshader = mix
            sout = "closure"
            j = j + 1u32
        }
        let _ = small.surface(sshader, sout)?
        let _ = s.mesh("Small Tile", [0.9, -1.0, 0.0, 2.9, -1.0, 0.0, 2.9, 1.0, 0.0, 0.9, 1.0, 0.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?.mat(small.mat)?
    } else if op == "fix_big" {
        let big = s.find_material("Big")?
        let g = big.graph()
        let _ = g.surface(g.bsdf(), "BSDF")?
    } else {
        let small = s.find_material("Small")?
        let g = small.graph()
        let _ = g.surface(g.bsdf(), "BSDF")?
    }
}
"#;

/// P-BB-09D-S07-2: multiple over-limit materials are named in descending
/// closure order, a clean sibling is never named, and relinking outputs prunes
/// dead chains so the remaining offender set shrinks accurately.
#[test]
fn t09d_s07_closure_multi_offender_dead_prune() {
    let prop = "P-BB-09D-S07-2";
    let Some(_worker) = require_cycles(prop) else {
        return;
    };
    let sb = Sandbox::new("t09-s07-2").unwrap();
    run_blood(
        &sb,
        "s",
        SCRIPT_MULTI_DESC,
        true,
        &[arg_s("op", "setup")],
        prop,
    );
    let (first, img1) = render_cycles_png(&sb, "s", "multi_initial.png", 0, 48, 16, 1, prop);
    assert!(img1.mean_luma > 0.0, "{prop}: initial render black");
    let w1 = shader_warnings(&first);
    assert_eq!(w1.len(), 1, "{prop}: initial warnings: {w1:?}");
    assert!(
        w1[0].starts_with(
            "Material 'Big' and material 'Small' exceed Cycles' shader closure limit (96 > 64 closures):"
        ),
        "{prop}: initial prefix: {}",
        w1[0]
    );
    assert!(
        !w1[0].contains("Clean"),
        "{prop}: clean sibling must not be named: {}",
        w1[0]
    );

    run_blood(
        &sb,
        "s",
        SCRIPT_MULTI_DESC,
        false,
        &[arg_s("op", "fix_big")],
        prop,
    );
    let (fixed_big, img2) =
        render_cycles_png(&sb, "s", "multi_fix_big.png", 0, 48, 16, 1, prop);
    assert!(img2.mean_luma > 0.0, "{prop}: fix_big render black");
    let w2 = shader_warnings(&fixed_big);
    assert_eq!(w2.len(), 1, "{prop}: after fix_big warnings: {w2:?}");
    assert!(
        w2[0].starts_with(
            "Material 'Small' exceeds Cycles' shader closure limit (72 > 64 closures):"
        ),
        "{prop}: after fix_big prefix: {}",
        w2[0]
    );
    assert!(
        !w2[0].contains("Big"),
        "{prop}: dead Big chain counted after relink: {}",
        w2[0]
    );
    assert!(
        !w2[0].contains("Clean"),
        "{prop}: clean named after fix_big: {}",
        w2[0]
    );

    run_blood(
        &sb,
        "s",
        SCRIPT_MULTI_DESC,
        false,
        &[arg_s("op", "fix_small")],
        prop,
    );
    let (fixed_small, img3) =
        render_cycles_png(&sb, "s", "multi_fix_small.png", 0, 48, 16, 1, prop);
    assert!(img3.mean_luma > 0.0, "{prop}: fix_small render black");
    let w3 = shader_warnings(&fixed_small);
    assert!(w3.is_empty(), "{prop}: expected no warnings after both fixes: {w3:?}");
}

const SCRIPT_DEAD_GHOST: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let op = baku.arg_str("op", "setup")
    if op == "setup" {
        s.sky(1.0, 1.0, 1.0)?
        let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, 0.0, 8.0).look_at(0.0, 0.0, 0.0) })?
        s.frame(0u32)?
        let dead = s.graph("DeadChain")?
        let dfirst = dead.principled()?
        let dshader = dfirst
        let dout = "BSDF"
        let i = 1u32
        while i < 6u32 {
            let layer = dead.principled()?
            let mix = dead.mix_shader(0.5)?.input("closure1", dshader, dout)?.input("closure2", layer, "BSDF")?
            dshader = mix
            dout = "closure"
            i = i + 1u32
        }
        let _ = dshader
        let _ = dout
        let _ = s.mesh("Dead Tile", [-1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 1.0, 0.0, -1.0, 1.0, 0.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?.mat(dead.mat)?
        let ghost = s.graph("Ghost")?
        let gfirst = ghost.bsdf()
        let gshader = gfirst
        let gout = "BSDF"
        let j = 1u32
        while j < 6u32 {
            let layer = ghost.principled()?
            let mix = ghost.mix_shader(0.5)?.input("closure1", gshader, gout)?.input("closure2", layer, "BSDF")?
            gshader = mix
            gout = "closure"
            j = j + 1u32
        }
        let _ = ghost.surface(gshader, gout)?
    } else if op == "attach" {
        let ghost = s.find_material("Ghost")?
        let _ = s.mesh("Ghost Tile", [0.9, -1.0, 0.0, 2.9, -1.0, 0.0, 2.9, 1.0, 0.0, 0.9, 1.0, 0.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?.mat(ghost)?
    } else {
        s.sky(0.2, 0.3, 0.4)?
        let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, 0.0, 8.0).look_at(0.0, 0.0, 0.0) })?
        s.frame(0u32)?
        let hidden = s.graph("Hidden Layers")?
        let hfirst = hidden.bsdf()
        let hshader = hfirst
        let hout = "BSDF"
        let k = 1u32
        while k < 6u32 {
            let layer = hidden.principled()?
            let mix = hidden.mix_shader(0.5)?.input("closure1", hshader, hout)?.input("closure2", layer, "BSDF")?
            hshader = mix
            hout = "closure"
            k = k + 1u32
        }
        let _ = hidden.surface(hshader, hout)?
        let tile = s.mesh("Hidden Tile", [-1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 1.0, 0.0, -1.0, 1.0, 0.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?.mat(hidden.mat)?
        tile.hide()?
    }
}
"#;

/// P-BB-09D-S07-3: dead/unconnected nodes and unassigned materials never warn;
/// attaching a mesh makes the material warn.
#[test]
fn t09d_s07_closure_dead_ghost_hidden_suppression() {
    let prop = "P-BB-09D-S07-3";
    let Some(_worker) = require_cycles(prop) else {
        return;
    };
    let sb = Sandbox::new("t09-s07-3").unwrap();
    run_blood(
        &sb,
        "s",
        SCRIPT_DEAD_GHOST,
        true,
        &[arg_s("op", "setup")],
        prop,
    );
    let (setup, img0) = render_cycles_png(&sb, "s", "dead_setup.png", 0, 48, 16, 1, prop);
    assert!(img0.mean_luma > 0.0, "{prop}: dead setup render black");
    let w0 = shader_warnings(&setup);
    assert!(
        w0.is_empty(),
        "{prop}: dead subgraph and unassigned Ghost must not warn: {w0:?}"
    );

    run_blood(
        &sb,
        "s",
        SCRIPT_DEAD_GHOST,
        false,
        &[arg_s("op", "attach")],
        prop,
    );
    let (attached, img1) = render_cycles_png(&sb, "s", "dead_attach.png", 0, 48, 16, 1, prop);
    assert!(img1.mean_luma > 0.0, "{prop}: attached Ghost render black");
    let w1 = shader_warnings(&attached);
    assert_eq!(w1.len(), 1, "{prop}: attached Ghost warnings: {w1:?}");
    assert!(
        w1[0].starts_with(
            "Material 'Ghost' exceeds Cycles' shader closure limit (72 > 64 closures):"
        ),
        "{prop}: attached Ghost prefix: {}",
        w1[0]
    );
    assert!(
        !w1[0].contains("DeadChain"),
        "{prop}: dead subgraph material named: {}",
        w1[0]
    );
}

/// P-BB-09D-S07-3: a hidden object's over-limit material is never compiled and
/// therefore does not warn.
#[test]
#[ignore = "known-bug: crates/ba-core/src/shader_limits.rs:266 (and native/ba-cycles-worker/scene.cpp:100) — hidden-in-render entity (visibility=0) is still synced to Cycles and collected by shaders(), so its over-limit material still warns"]
fn t09d_s07_hidden_material_suppression() {
    let prop = "P-BB-09D-S07-3";
    let Some(_worker) = require_cycles(prop) else {
        return;
    };
    let sb = Sandbox::new("t09-s07-3-hidden").unwrap();
    run_blood(
        &sb,
        "s",
        SCRIPT_DEAD_GHOST,
        true,
        &[arg_s("op", "hidden")],
        prop,
    );
    let (hidden, img) = render_cycles_png(&sb, "s", "dead_hidden.png", 0, 48, 16, 1, prop);
    assert_eq!(img.width, 48, "{prop}: hidden render width");
    let w = shader_warnings(&hidden);
    assert!(
        w.is_empty(),
        "{prop}: hidden object material must not warn: {w:?}"
    );
}

const SCRIPT_RUN_LAYERS: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(1.0, 1.0, 1.0)?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, 0.0, 8.0).look_at(0.0, 0.0, 0.0) })?
    s.frame(0u32)?
    let g = s.graph("Run Layers")?
    let first = g.bsdf()
    let shader = first
    let outlet = "BSDF"
    let i = 1u32
    while i < 6u32 {
        let layer = g.principled()?
        let mix = g.mix_shader(0.5)?.input("closure1", shader, outlet)?.input("closure2", layer, "BSDF")?
        shader = mix
        outlet = "closure"
        i = i + 1u32
    }
    let _ = g.surface(shader, outlet)?
    let _ = s.mesh("Run Tile", [-1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 1.0, 0.0, -1.0, 1.0, 0.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?.mat(g.mat)?
}
"#;

/// P-BB-09D-S07-4: strict_warnings:true never fails on ordinary shader-limit
/// warnings (frame and sequence), and program.run reports the same warning
/// with its fix hint.
#[test]
fn t09d_s07_strict_warnings_and_program_run() {
    let prop = "P-BB-09D-S07-4";
    let Some(_worker) = require_cycles(prop) else {
        return;
    };
    let sb = Sandbox::new("t09-s07-4").unwrap();
    run_blood(&sb, "s", SCRIPT_RUN_LAYERS, true, &[], prop);
    let expected_prefix =
        "Material 'Run Layers' exceeds Cycles' shader closure limit (72 > 64 closures):";

    let strict_path = sb.path("strict_true.png");
    let strict = rpc_ok(
        &sb,
        "s",
        "render.frame",
        json!({
            "frame": 0, "path": strict_path, "width": 32, "height": 16, "samples": 1,
            "denoise": false, "engine": "CYCLES", "device": "CPU", "strict_warnings": true
        }),
        prop,
    );
    let degraded = strict
        .get("degraded_warnings")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    assert_eq!(degraded, 0, "{prop}: shader warning became degraded: {strict}");
    let ws = shader_warnings(&strict);
    assert_eq!(ws.len(), 1, "{prop}: strict frame warnings: {ws:?}");
    assert!(ws[0].starts_with(expected_prefix), "{prop}: strict prefix: {}", ws[0]);
    assert!(ws[0].contains("Fix:"), "{prop}: strict fix hint missing: {}", ws[0]);
    let img_strict = read_image(&strict_path).expect("strict true png");
    assert_eq!(img_strict.width, 32, "{prop}: strict image width");
    assert!(img_strict.mean_luma > 0.0, "{prop}: strict image black");

    let relaxed = rpc_ok(
        &sb,
        "s",
        "render.frame",
        json!({
            "frame": 0, "path": sb.path("strict_false.png"), "width": 32, "height": 16,
            "samples": 1, "denoise": false, "engine": "CYCLES", "device": "CPU",
            "strict_warnings": false
        }),
        prop,
    );
    assert_eq!(
        shader_warnings(&relaxed),
        ws,
        "{prop}: strict/relaxed warning mismatch"
    );

    let seq_dir = sb.path("seq_out");
    fs::create_dir_all(&seq_dir).unwrap();
    let seq = rpc_ok(
        &sb,
        "s",
        "render.sequence",
        json!({
            "out_dir": seq_dir, "frame_start": 1, "frame_end": 2, "frame_step": 1,
            "width": 16, "height": 8, "samples": 1, "denoise": false,
            "engine": "CYCLES", "device": "CPU", "strict_warnings": true
        }),
        prop,
    );
    let seq_warnings = shader_warnings(&seq);
    assert_eq!(seq_warnings, ws, "{prop}: sequence warning mismatch");
    let png_count = fs::read_dir(&seq_dir)
        .unwrap()
        .filter_map(Result::ok)
        .filter(|e| e.path().extension().is_some_and(|ext| ext == "png"))
        .count();
    assert_eq!(png_count, 2, "{prop}: expected 2 sequence frames");

    let _ = rpc_ok(&sb, "s", "session.reset", json!({}), prop);
    let run_path = sb.path("program_run.png");
    let prog = rpc_ok(
        &sb,
        "s",
        "program.run",
        json!({
            "code": SCRIPT_RUN_LAYERS,
            "denoise": false,
            "include_qa": false,
            "size": "32x16",
            "spp": 1,
            "device": "CPU",
            "post_render": {
                "still": {
                    "path": run_path, "width": 32, "height": 16, "samples": 1, "frame": 0
                }
            }
        }),
        prop,
    );
    assert_eq!(prog["ok"], Value::Bool(true), "{prop}: program.run not ok: {prog}");
    let prog_warnings = shader_warnings(&prog);
    assert_eq!(prog_warnings.len(), 1, "{prop}: program.run warnings: {prog_warnings:?}");
    assert!(
        prog_warnings[0].starts_with(expected_prefix),
        "{prop}: program.run prefix: {}",
        prog_warnings[0]
    );
    let img_run = read_image(&run_path).expect("program.run png");
    assert_eq!(img_run.width, 32, "{prop}: program.run image width");
    assert!(img_run.mean_luma > 0.0, "{prop}: program.run image black");
}

const SCRIPT_MIXED: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let p = baku.arg_u32("p", 0u32)
    let gcount = baku.arg_u32("g", 0u32)
    let ecount = baku.arg_u32("e", 0u32)
    let scount = baku.arg_u32("s", 0u32)
    s.sky(1.0, 1.0, 1.0)?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, 0.0, 8.0).look_at(0.0, 0.0, 0.0) })?
    s.frame(0u32)?
    let g = s.graph("Mixed Count")?
    let shader = g.bsdf()
    let outlet = "BSDF"
    let i = 1u32
    while i < p {
        let layer = g.principled()?
        let mix = g.mix_shader(0.5)?.input("closure1", shader, outlet)?.input("closure2", layer, "BSDF")?
        shader = mix
        outlet = "closure"
        i = i + 1u32
    }
    let j = 0u32
    while j < gcount {
        let layer = g.glass(1.45, 0.0)?
        let mix = g.mix_shader(0.5)?.input("closure1", shader, outlet)?.input("closure2", layer, "BSDF")?
        shader = mix
        outlet = "closure"
        j = j + 1u32
    }
    let k = 0u32
    while k < ecount {
        let layer = g.emission([0.5, 0.6, 0.7], 1.0)?
        let mix = g.mix_shader(0.5)?.input("closure1", shader, outlet)?.input("closure2", layer, "emission")?
        shader = mix
        outlet = "closure"
        k = k + 1u32
    }
    let l = 0u32
    while l < scount {
        let layer = g.node("subsurface_scattering")?
        let mix = g.mix_shader(0.5)?.input("closure1", shader, outlet)?.input("closure2", layer, "BSSRDF")?
        shader = mix
        outlet = "closure"
        l = l + 1u32
    }
    let _ = g.surface(shader, outlet)?
    let _ = s.mesh("Mixed Tile", [-1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 1.0, 0.0, -1.0, 1.0, 0.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?.mat(g.mat)?
}
"#;

/// P-BB-09D-S07-5: mixed closure-node counts sum 12 per Principled, 2 per
/// Glass, 0 per Emission (Cycles 5.3 counts no closure type for EmissionNode),
/// 3 per Subsurface Scattering, 0 per Mix Shader; the warning appears exactly
/// when the reachable sum exceeds 64 and is stable on a reset session rerun
/// with identical arguments.
#[test]
fn t09d_s07_closure_mixed_node_pbt() {
    let prop = "P-BB-09D-S07-5";
    let Some(_worker) = require_cycles(prop) else {
        return;
    };
    let sb = Sandbox::new("t09-s07-5").unwrap();
    bb_property(prop, 5, gens::u32_range(0..=4), |_cx, idx| {
        let (p, g, e, s) = match idx {
            0 => (5u32, 2u32, 0u32, 0u32),
            1 => (5u32, 2u32, 1u32, 0u32),
            2 => (5u32, 1u32, 0u32, 1u32),
            3 => (4u32, 6u32, 0u32, 2u32),
            _ => (4u32, 4u32, 2u32, 1u32),
        };
        let expected = 12u32 * p + 2u32 * g + 3u32 * s;
        let args = [arg_u("p", p), arg_u("g", g), arg_u("e", e), arg_u("s", s)];
        run_blood(&sb, "s", SCRIPT_MIXED, true, &args, prop);
        let (res, img) =
            render_cycles_png(&sb, "s", &format!("mixed_a_{idx}.png"), 0, 32, 8, 1, prop);
        assert_eq!(img.width, 32, "{prop}: idx {idx} width");
        assert!(img.mean_luma > 0.0, "{prop}: idx {idx} rendered black");
        let warnings = shader_warnings(&res);
        if expected <= 64 {
            assert!(
                warnings.is_empty(),
                "{prop}: ({p},{g},{e},{s})={expected} must fit: {warnings:?}"
            );
        } else {
            assert_eq!(
                warnings.len(),
                1,
                "{prop}: ({p},{g},{e},{s})={expected} warnings: {warnings:?}"
            );
            let prefix = format!(
                "Material 'Mixed Count' exceeds Cycles' shader closure limit ({expected} > 64 closures):"
            );
            assert!(
                warnings[0].starts_with(&prefix),
                "{prop}: idx {idx} expected {expected}: {}",
                warnings[0]
            );
            assert!(
                warnings[0].contains("Fix:"),
                "{prop}: idx {idx} fix missing: {}",
                warnings[0]
            );
        }
        run_blood(&sb, "s", SCRIPT_MIXED, true, &args, prop);
        let (res2, img2) =
            render_cycles_png(&sb, "s", &format!("mixed_b_{idx}.png"), 0, 32, 8, 1, prop);
        assert_eq!(img2.width, 32, "{prop}: idx {idx} rerun width");
        assert_eq!(
            shader_warnings(&res2),
            warnings,
            "{prop}: idx {idx} rerun warning drift"
        );
    })
    .check();
}

const SCRIPT_PRINCIPLED_PARAMS: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let mode = baku.arg_str("mode", "five")
    let count = if mode == "five" { 5u32 } else { 6u32 }
    s.sky(1.0, 1.0, 1.0)?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, 0.0, 8.0).look_at(0.0, 0.0, 0.0) })?
    s.frame(0u32)?
    let g = s.graph("Param Layers")?
    let first = g.bsdf()
        .float("coat", 1.0)?
        .float("transmission", 1.0)?
        .float("sheen_weight", 1.0)?
        .float("subsurface_weight", 1.0)?
    let shader = first
    let outlet = "BSDF"
    let i = 1u32
    while i < count {
        let layer = g.principled()?
            .float("coat", 1.0)?
            .float("transmission", 1.0)?
            .float("sheen_weight", 1.0)?
            .float("subsurface_weight", 1.0)?
        let mix = g.mix_shader(0.5)?.input("closure1", shader, outlet)?.input("closure2", layer, "BSDF")?
        shader = mix
        outlet = "closure"
        i = i + 1u32
    }
    let _ = g.surface(shader, outlet)?
    let _ = s.mesh("Param Tile", [-1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 1.0, 0.0, -1.0, 1.0, 0.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?.mat(g.mat)?
}
"#;

/// P-BB-09D-S07-6: Principled BSDF costs 12 closures regardless of coat,
/// transmission, sheen and subsurface weights, and the over-limit verdict for
/// 6 layered Principled nodes survives session save/reset/open.
#[test]
fn t09d_s07_principled_params_save_reopen() {
    let prop = "P-BB-09D-S07-6";
    let Some(_worker) = require_cycles(prop) else {
        return;
    };
    let sb = Sandbox::new("t09-s07-6").unwrap();

    run_blood(
        &sb,
        "s",
        SCRIPT_PRINCIPLED_PARAMS,
        true,
        &[arg_s("mode", "five")],
        prop,
    );
    let (five, img_five) =
        render_cycles_png(&sb, "s", "params_five.png", 0, 32, 8, 1, prop);
    assert!(img_five.mean_luma > 0.0, "{prop}: five-layer render black");
    let w_five = shader_warnings(&five);
    assert!(
        w_five.is_empty(),
        "{prop}: 5 layered Principled (60) must fit even with all params 1.0: {w_five:?}"
    );

    run_blood(
        &sb,
        "s",
        SCRIPT_PRINCIPLED_PARAMS,
        true,
        &[arg_s("mode", "six")],
        prop,
    );
    let (six, img_six) = render_cycles_png(&sb, "s", "params_six.png", 0, 32, 8, 1, prop);
    assert!(img_six.mean_luma > 0.0, "{prop}: six-layer render black");
    let w_six = shader_warnings(&six);
    assert_eq!(w_six.len(), 1, "{prop}: six-layer warnings: {w_six:?}");
    let prefix =
        "Material 'Param Layers' exceeds Cycles' shader closure limit (72 > 64 closures):";
    assert!(
        w_six[0].starts_with(prefix),
        "{prop}: six-layer prefix: {}",
        w_six[0]
    );
    assert!(
        w_six[0].contains("Fix:"),
        "{prop}: six-layer fix missing: {}",
        w_six[0]
    );

    let save_path = sb.path("param_layers.blend");
    let save_str = save_path.to_string_lossy().into_owned();
    let _ = rpc_ok(
        &sb,
        "s",
        "session.save",
        json!({"path": save_str, "copy": true}),
        prop,
    );
    assert!(
        fs::metadata(&save_path).is_ok_and(|m| m.len() > 0),
        "{prop}: saved scene file missing or empty"
    );
    let _ = rpc_ok(&sb, "s", "session.reset", json!({}), prop);
    let _ = rpc_ok(&sb, "s", "session.open", json!({"path": save_str}), prop);

    let (reopen, img_reopen) =
        render_cycles_png(&sb, "s", "params_reopen.png", 0, 32, 8, 1, prop);
    assert_eq!(img_reopen.width, 32, "{prop}: reopen width");
    assert!(img_reopen.mean_luma > 0.0, "{prop}: reopen render black");
    assert_eq!(
        shader_warnings(&reopen),
        w_six,
        "{prop}: warning changed across save/reset/open"
    );
}

const SCRIPT_UNUSED_SLOT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(1.0, 1.0, 1.0)?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, 0.0, 8.0).look_at(0.0, 0.0, 0.0) })?
    s.frame(0u32)?
    let big = s.graph("Big")?
    let bfirst = big.bsdf()
    let bshader = bfirst
    let bout = "BSDF"
    let i = 1u32
    while i < 8u32 {
        let layer = big.principled()?
        let mix = big.mix_shader(0.5)?.input("closure1", bshader, bout)?.input("closure2", layer, "BSDF")?
        bshader = mix
        bout = "closure"
        i = i + 1u32
    }
    let _ = big.surface(bshader, bout)?
    let unused = s.graph("Unused")?
    let ufirst = unused.bsdf()
    let ushader = ufirst
    let uout = "BSDF"
    let j = 1u32
    while j < 6u32 {
        let layer = unused.principled()?
        let mix = unused.mix_shader(0.5)?.input("closure1", ushader, uout)?.input("closure2", layer, "BSDF")?
        ushader = mix
        uout = "closure"
        j = j + 1u32
    }
    let _ = unused.surface(ushader, uout)?
    let tile = s.mesh("Used Tile", [-1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 1.0, 0.0, -1.0, 1.0, 0.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?.mat(big.mat)?
    let _ = tile.set_material_slot(1u32, unused.mat)?
}
"#;

/// P-BB-09D-S07-7: an over-limit material in an object slot with zero
/// referencing faces is still compiled by Cycles (matching Blender 5.3
/// `find_used_shaders`) and reported as a co-offender alongside the used slot.
#[test]
fn t09d_s07_unused_slot_co_offender_parity() {
    let prop = "P-BB-09D-S07-7";
    let Some(_worker) = require_cycles(prop) else {
        return;
    };
    let sb = Sandbox::new("t09-s07-7").unwrap();
    run_blood(&sb, "s", SCRIPT_UNUSED_SLOT, true, &[], prop);
    let (res, img) = render_cycles_png(&sb, "s", "unused_slot.png", 0, 32, 8, 1, prop);
    assert!(img.mean_luma > 0.0, "{prop}: render black");
    let warnings = shader_warnings(&res);
    assert_eq!(warnings.len(), 1, "{prop}: warnings: {warnings:?}");
    assert!(
        warnings[0].starts_with(
            "Material 'Big' and material 'Unused' exceed Cycles' shader closure limit (96 > 64 closures):"
        ),
        "{prop}: expected both slot materials reported: {}",
        warnings[0]
    );
}

const SCRIPT_IDENTICAL_OVER64: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.2, 0.2, 0.2)?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, 0.0, 8.0).look_at(0.0, 0.0, 0.0) })?
    s.frame(0u32)?
    let m0 = s.graph("M0")?
    let a0 = m0.principled()?
    let a1 = m0.principled()?
    let acc0 = m0.mix_shader(0.5)?.input("closure1", a0, "BSDF")?.input("closure2", a1, "BSDF")?
    let i = 2u32
    while i < 8u32 {
        let layer = m0.principled()?
        acc0 = m0.mix_shader(0.5)?.input("closure1", acc0, "closure")?.input("closure2", layer, "BSDF")?
        i = i + 1u32
    }
    let _ = m0.surface(acc0, "closure")?

    let m1 = s.graph("M1")?
    let b0 = m1.principled()?
    let b1 = m1.principled()?
    let acc1 = m1.mix_shader(0.5)?.input("closure1", b0, "BSDF")?.input("closure2", b1, "BSDF")?
    let j = 2u32
    while j < 8u32 {
        let layer = m1.principled()?
        acc1 = m1.mix_shader(0.5)?.input("closure1", acc1, "closure")?.input("closure2", layer, "BSDF")?
        j = j + 1u32
    }
    let _ = m1.surface(acc1, "closure")?

    let _ = s.mesh("Left", [-2.0, -1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -2.0, 1.0, 0.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?.mat(m0.mat)?
    let _ = s.mesh("Right", [0.0, -1.0, 0.0, 2.0, -1.0, 0.0, 2.0, 1.0, 0.0, 0.0, 1.0, 0.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?.mat(m1.mat)?
}
"#;

/// P-BB-09D-S07-8: two distinct live materials with identical over-64-closure
/// graphs must both be named in the closure-limit warning.
#[test]
#[ignore = "known-bug: crates/ba-core/src/shader_limits.rs:303 — shaders() deduplicates by graph hash via seen.insert(*hash) and keeps only one owner, omitting a second distinct material with an identical over-limit graph"]
fn t09d_s07_identical_over_limit_materials_both_named() {
    let prop = "P-BB-09D-S07-8";
    let Some(_worker) = require_cycles(prop) else {
        return;
    };
    let sb = Sandbox::new("t09-s07-8").unwrap();
    run_blood(&sb, "s", SCRIPT_IDENTICAL_OVER64, true, &[], prop);
    let (res, img) = render_cycles_png(&sb, "s", "ident_over64.png", 0, 32, 8, 1, prop);
    assert_eq!((img.width, img.height), (32, 8), "{prop}: render dims");
    let warnings = shader_warnings(&res);
    assert_eq!(warnings.len(), 1, "{prop}: warnings: {warnings:?}");
    assert!(
        warnings[0].contains("'M0'") && warnings[0].contains("'M1'"),
        "{prop}: expected both 'M0' and 'M1' named in warning: {}",
        warnings[0]
    );
}
