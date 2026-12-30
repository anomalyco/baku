//! T09 deep Wave 2: multi-material face-index slots, slot swap/append/clear,
//! shared mesh/material propagation, join dedup/remap and persistence
//! (`P-BB-09D-S05-1` .. `P-BB-09D-S05-5`).

use crate::common::{
    arg_b, arg_s, arg_u, blood_stdout, exr_rgb_roi_mean, inspect_mesh, near, render_cycles_exr,
    reset_scene, rpc_ok, run_blood,
};
use ba_tear_bb::{Sandbox, bb_property, require_cycles};
use serde_json::json;
use tear_pbt::prelude::*;

const P1: &str = "P-BB-09D-S05-1";
const P2: &str = "P-BB-09D-S05-2";
const P3: &str = "P-BB-09D-S05-3";
const P4: &str = "P-BB-09D-S05-4";
const P5: &str = "P-BB-09D-S05-5";

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

fn tagged_u32s(stdout: &str, tag: &str, prop: &str) -> Vec<u32> {
    let prefix = format!("{tag} ");
    stdout
        .lines()
        .filter_map(|line| line.strip_prefix(&prefix))
        .map(|raw| {
            raw.trim()
                .parse::<u32>()
                .unwrap_or_else(|e| panic!("{prop}: bad {tag} value {raw:?}: {e}"))
        })
        .collect()
}

fn tagged_u32(stdout: &str, tag: &str, prop: &str) -> u32 {
    let vals = tagged_u32s(stdout, tag, prop);
    assert_eq!(
        vals.len(),
        1,
        "{prop}: expected exactly one {tag} line in stdout:\n{stdout}"
    );
    vals[0]
}

fn named(names: &[&str]) -> Vec<Option<String>> {
    names.iter().map(|n| Some((*n).to_owned())).collect()
}

fn slot_names(sb: &Sandbox, session: &str, obj: &str, prop: &str) -> Vec<Option<String>> {
    let v = rpc_ok(
        sb,
        session,
        "scene.object_inspect",
        json!({ "name": obj }),
        prop,
    );
    v["materials"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: object_inspect materials missing: {v}"))
        .iter()
        .map(|m| m.as_str().map(str::to_owned))
        .collect()
}

fn assert_dominant(prop: &str, what: &str, rgb: [f64; 3], main: usize) {
    assert!(
        rgb[main] > 0.5,
        "{prop}: {what} expected channel {main} bright, got {rgb:?}"
    );
    for (i, &v) in rgb.iter().enumerate() {
        if i != main {
            assert!(
                v < 0.1,
                "{prop}: {what} expected channel {i} dark, got {rgb:?}"
            );
        }
    }
}

const LEFT_ROI: (usize, usize, usize, usize) = (6, 5, 11, 11);
const RIGHT_ROI: (usize, usize, usize, usize) = (21, 5, 26, 11);

// ---------------------------------------------------------------------------
// Blood scripts (constant; parameters arrive through baku.arg_*)
// ---------------------------------------------------------------------------

const SCRIPT_SWAP: &str = r#"use baku;

priv fn say(line: str) needs { std.sys.Stdio } {
    std.sys.Stdio.write_out(std.bytes.of_str("${line}\n")) ?? ()
}

pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let swap = baku.arg_bool("swap", false)
    let red = if swap {
        s.find_material("Red")?
    } else {
        s.material("Red", baku.pbr(1.0, 0.0, 0.0, 0.0, 0.5).emit(1.0, 0.0, 0.0, 1.0))?
    }
    let blue = if swap {
        s.find_material("Blue")?
    } else {
        s.material("Blue", baku.pbr(0.0, 0.0, 1.0, 0.0, 0.5).emit(0.0, 0.0, 1.0, 1.0))?
    }
    let merged = if swap {
        s.object("Left")?
    } else {
        let a = s.box("Left", 1.0, 1.0, 0.2)?
        let _ = a.mat(red)?
        let _ = a.at(-1.0, 0.0, 0.0)?
        let b = s.box("Right", 1.0, 1.0, 0.2)?
        let _ = b.mat(blue)?
        let _ = b.at(1.0, 0.0, 0.0)?
        let m = a.join([b])?
        m
    }
    if swap {
        let _ = merged.set_material_slot(0u32, blue)?
        let _ = merged.set_material_slot(1u32, red)?
    }
    let md = merged.read_mesh()?
    for v in md.face_materials {
        say("FM ${v}")
    }
    if !swap {
        s.sky(0.0, 0.0, 0.0)?
        let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, 0.0, 6.0).look_at(0.0, 0.0, 0.0) })?
        s.frame(0u32)?
    }
}
"#;

const SCRIPT_SHARED: &str = r#"use baku;

priv fn say(line: str) needs { std.sys.Stdio } {
    std.sys.Stdio.write_out(std.bytes.of_str("${line}\n")) ?? ()
}

pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let op = baku.arg_str("op", "setup")
    if op == "setup" {
        let m = s.material("M", baku.pbr(0.2, 0.2, 0.2, 0.0, 0.5).emit(1.0, 0.0, 0.0, 1.0))?
        let a = s.mesh("Tile", [-0.5, -0.5, 0.0, 0.5, -0.5, 0.0, 0.5, 0.5, 0.0, -0.5, 0.5, 0.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?
        let _ = a.mat(m)?
        let _ = a.at(-1.0, 0.0, 0.0)?
        let b = a.instance("TileShared")?
        let _ = b.move_by(2.0, 0.0, 0.0)?
        s.sky(0.0, 0.0, 0.0)?
        let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, 0.0, 6.0).look_at(0.0, 0.0, 0.0) })?
        s.frame(0u32)?
        say("SETUP OK")
    }
    if op == "recolor" {
        let m = s.find_material("M")?
        let _ = m.set_emission_color(0.0, 1.0, 0.0)?
        let _ = m.set_emission_strength(1.0)?
        let _ = m.set_base_color(0.0, 1.0, 0.0)?
        say("RECOLOR OK")
    }
    if op == "reassign" {
        let m2 = s.material("M2", baku.pbr(0.0, 0.0, 1.0, 0.0, 0.5).emit(0.0, 0.0, 1.0, 1.0))?
        let a = s.object("Tile")?
        let copy = a.duplicate("TileCopy")?
        let _ = copy.move_by(0.0, 2.0, 0.0)?
        let _ = a.set_material_slot(0u32, m2)?
        say("REASSIGN OK")
    }
}
"#;

const SCRIPT_SLOTS: &str = r#"use baku;

priv fn say(line: str) needs { std.sys.Stdio } {
    std.sys.Stdio.write_out(std.bytes.of_str("${line}\n")) ?? ()
}

pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let mode = baku.arg_str("mode", "setup")
    if mode == "setup" {
        let red = s.material("Red", baku.pbr(1.0, 0.0, 0.0, 0.0, 0.5).emit(1.0, 0.0, 0.0, 1.0))?
        let blue = s.material("Blue", baku.pbr(0.0, 0.0, 1.0, 0.0, 0.5).emit(0.0, 0.0, 1.0, 1.0))?
        let green = s.material("Green", baku.pbr(0.0, 1.0, 0.0, 0.0, 0.5).emit(0.0, 1.0, 0.0, 1.0))?
        let a = s.box("Left", 1.0, 1.0, 0.2)?
        let _ = a.mat(red)?
        let _ = a.at(-1.0, 0.0, 0.0)?
        let b = s.box("Right", 1.0, 1.0, 0.2)?
        let _ = b.mat(blue)?
        let _ = b.at(1.0, 0.0, 0.0)?
        let merged = a.join([b])?
        let _ = merged.set_material_slot(0u32, blue)?
        let _ = merged.set_material_slot(1u32, red)?
        let _ = merged.set_material_slot(2u32, green)?
        let st_set = try {
            let _ = merged.set_material_slot(4u32, green)?;
            0u32
        } catch {
            baku.BaError { status } => status.to_u32()
        }
        say("OOB_SET ${st_set}")
        let st_clr = try {
            let _ = merged.clear_material_slot(4u32)?;
            0u32
        } catch {
            baku.BaError { status } => status.to_u32()
        }
        say("OOB_CLR ${st_clr}")
        let md = merged.read_mesh()?
        for v in md.face_materials {
            say("FM ${v}")
        }
        s.sky(0.0, 0.0, 0.0)?
        let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, 0.0, 6.0).look_at(0.0, 0.0, 0.0) })?
        s.frame(0u32)?
    }
    if mode == "inspect" {
        let o = s.object("Left")?
        let md = o.read_mesh()?
        for v in md.face_materials {
            say("FM ${v}")
        }
    }
    if mode == "clear_slot" {
        let o = s.object("Left")?
        let _ = o.clear_material_slot(1u32)?
        let md = o.read_mesh()?
        for v in md.face_materials {
            say("FM ${v}")
        }
    }
    if mode == "clear_all" {
        let o = s.object("Left")?
        let _ = o.clear_materials()?
        let md = o.read_mesh()?
        for v in md.face_materials {
            say("FM ${v}")
        }
    }
}
"#;

const SCRIPT_DEDUP: &str = r#"use baku;

priv fn say(line: str) needs { std.sys.Stdio } {
    std.sys.Stdio.write_out(std.bytes.of_str("${line}\n")) ?? ()
}

pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let a_mat = s.material("A", baku.pbr(0.8, 0.1, 0.1, 0.0, 0.5))?
    let b_mat = s.material("B", baku.pbr(0.1, 0.8, 0.1, 0.0, 0.5))?
    let c_mat = s.material("C", baku.pbr(0.1, 0.1, 0.8, 0.0, 0.5))?
    let a = s.box("A", 1.0, 1.0, 1.0)?
    let _ = a.mat(a_mat)?
    let b = s.box("B", 1.0, 1.0, 1.0)?
    let _ = b.mat(b_mat)?
    let _ = b.at(2.0, 0.0, 0.0)?
    let c = s.box("C", 1.0, 1.0, 1.0)?
    let _ = c.mat(c_mat)?
    let _ = c.at(4.0, 0.0, 0.0)?
    let d = s.box("D", 1.0, 1.0, 1.0)?
    let _ = d.mat(a_mat)?
    let _ = d.at(6.0, 0.0, 0.0)?
    let merged = a.join([b, c, d])?
    let md = merged.read_mesh()?
    for v in md.face_materials {
        say("FM ${v}")
    }
    let e = s.box("E", 1.0, 1.0, 1.0)?
    let _ = e.mat(a_mat)?
    let f = s.box("F", 1.0, 1.0, 1.0)?
    let _ = f.mat(b_mat)?
    let st_self = try {
        let _ = e.join([e])?;
        0u32
    } catch {
        baku.BaError { status } => status.to_u32()
    }
    say("SELF ${st_self}")
    let st_dup = try {
        let _ = e.join([f, f])?;
        0u32
    } catch {
        baku.BaError { status } => status.to_u32()
    }
    say("DUP ${st_dup}")
}
"#;

const SCRIPT_PBT: &str = r#"use baku;

priv fn say(line: str) needs { std.sys.Stdio } {
    std.sys.Stdio.write_out(std.bytes.of_str("${line}\n")) ?? ()
}

pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let k = baku.arg_u32("k", 0u32)
    let extra = baku.arg_u32("extra", 0u32)
    let swap = baku.arg_bool("swap", false)
    let clear_all = baku.arg_bool("clear_all", false)
    let red = s.material("Red", baku.pbr(1.0, 0.0, 0.0, 0.0, 0.5))?
    let blue = s.material("Blue", baku.pbr(0.0, 0.0, 1.0, 0.0, 0.5))?
    let a = s.box("Left", 1.0, 1.0, 0.2)?
    let _ = a.mat(red)?
    let _ = a.at(-1.0, 0.0, 0.0)?
    let b = s.box("Right", 1.0, 1.0, 0.2)?
    let _ = b.mat(blue)?
    let _ = b.at(1.0, 0.0, 0.0)?
    let merged = a.join([b])?
    let md = merged.read_mesh()?
    for v in md.face_materials {
        say("FMBASE ${v}")
    }
    if swap {
        let _ = merged.set_material_slot(0u32, blue)?
        let _ = merged.set_material_slot(1u32, red)?
    }
    if extra > 0u32 {
        let m0 = s.material("Extra0", baku.pbr(0.5, 0.5, 0.5, 0.0, 0.5))?
        let _ = merged.set_material_slot(2u32, m0)?
    }
    if extra > 1u32 {
        let m1 = s.material("Extra1", baku.pbr(0.5, 0.5, 0.5, 0.0, 0.5))?
        let _ = merged.set_material_slot(3u32, m1)?
    }
    let st = try {
        let _ = merged.clear_material_slot(k)?;
        0u32
    } catch {
        baku.BaError { status } => status.to_u32()
    }
    say("CLEARST ${st}")
    let md2 = merged.read_mesh()?
    for v in md2.face_materials {
        say("FMA ${v}")
    }
    if clear_all {
        let _ = merged.clear_materials()?
        let md3 = merged.read_mesh()?
        for v in md3.face_materials {
            say("FMC ${v}")
        }
    }
}
"#;

// ---------------------------------------------------------------------------
// P-BB-09D-S05-1: join two single-material boxes, swap slots, rendered ROI flips
// ---------------------------------------------------------------------------

#[test]
fn t09d_s05_join_slot_swap_flips_rendered_roi_colors() {
    let Some(_worker) = require_cycles(P1) else {
        return;
    };
    let sb = Sandbox::new("t09-s05-swap").unwrap();
    let r0 = run_blood(&sb, "s", SCRIPT_SWAP, true, &[arg_s("swap", "0")], P1);
    let faces0 = tagged_u32s(blood_stdout(&r0), "FM", P1);
    assert_eq!(faces0.len(), 24, "{P1}: joined face count {faces0:?}");
    assert!(
        faces0[..12].iter().all(|&m| m == 0),
        "{P1}: left box faces must map to slot 0: {faces0:?}"
    );
    assert!(
        faces0[12..].iter().all(|&m| m == 1),
        "{P1}: right box faces must map to slot 1: {faces0:?}"
    );
    assert_eq!(
        slot_names(&sb, "s", "Left", P1),
        named(&["Red", "Blue"]),
        "{P1}: slot order after join"
    );

    let (_res0, info0) = render_cycles_exr(&sb, "s", "swap0.exr", 0, 32, 16, 1, P1);
    let (x0, y0, x1, y1) = LEFT_ROI;
    assert_dominant(
        P1,
        "pre-swap left ROI",
        exr_rgb_roi_mean(&info0, x0, y0, x1, y1),
        0,
    );
    let (x0, y0, x1, y1) = RIGHT_ROI;
    assert_dominant(
        P1,
        "pre-swap right ROI",
        exr_rgb_roi_mean(&info0, x0, y0, x1, y1),
        2,
    );

    let r1 = run_blood(&sb, "s", SCRIPT_SWAP, false, &[arg_s("swap", "1")], P1);
    let faces1 = tagged_u32s(blood_stdout(&r1), "FM", P1);
    assert_eq!(
        faces1, faces0,
        "{P1}: swapping slot materials must not alter face_materials"
    );
    assert_eq!(
        slot_names(&sb, "s", "Left", P1),
        named(&["Blue", "Red"]),
        "{P1}: slot order after swap"
    );

    let (_res1, info1) = render_cycles_exr(&sb, "s", "swap1.exr", 0, 32, 16, 1, P1);
    let (x0, y0, x1, y1) = LEFT_ROI;
    let left1 = exr_rgb_roi_mean(&info1, x0, y0, x1, y1);
    assert_dominant(P1, "post-swap left ROI", left1, 2);
    let (x0, y0, x1, y1) = RIGHT_ROI;
    let right1 = exr_rgb_roi_mean(&info1, x0, y0, x1, y1);
    assert_dominant(P1, "post-swap right ROI", right1, 0);
}

// ---------------------------------------------------------------------------
// P-BB-09D-S05-2: shared material edit updates both objects' pixels; instance
// shares mesh slot reassignment while duplicate stays isolated
// ---------------------------------------------------------------------------

#[test]
fn t09d_s05_shared_material_and_mesh_slot_edit_updates_all_objects_pixels() {
    let Some(_worker) = require_cycles(P2) else {
        return;
    };
    let sb = Sandbox::new("t09-s05-shared").unwrap();
    run_blood(&sb, "s", SCRIPT_SHARED, true, &[arg_s("op", "setup")], P2);
    assert_eq!(slot_names(&sb, "s", "Tile", P2), named(&["M"]), "{P2}: tile slot");
    assert_eq!(
        slot_names(&sb, "s", "TileShared", P2),
        named(&["M"]),
        "{P2}: instance slot"
    );

    let (_r0, info0) = render_cycles_exr(&sb, "s", "shared0.exr", 0, 32, 16, 1, P2);
    let (x0, y0, x1, y1) = LEFT_ROI;
    assert_dominant(
        P2,
        "pre-edit left ROI",
        exr_rgb_roi_mean(&info0, x0, y0, x1, y1),
        0,
    );
    let (x0, y0, x1, y1) = RIGHT_ROI;
    assert_dominant(
        P2,
        "pre-edit right ROI",
        exr_rgb_roi_mean(&info0, x0, y0, x1, y1),
        0,
    );

    run_blood(&sb, "s", SCRIPT_SHARED, false, &[arg_s("op", "recolor")], P2);
    let (_r1, info1) = render_cycles_exr(&sb, "s", "shared1.exr", 0, 32, 16, 1, P2);
    let (x0, y0, x1, y1) = LEFT_ROI;
    let left1 = exr_rgb_roi_mean(&info1, x0, y0, x1, y1);
    assert_dominant(P2, "post-edit left ROI", left1, 1);
    let (x0, y0, x1, y1) = RIGHT_ROI;
    let right1 = exr_rgb_roi_mean(&info1, x0, y0, x1, y1);
    assert_dominant(P2, "post-edit right ROI", right1, 1);
    for (c, (l, r)) in left1.iter().zip(right1.iter()).enumerate() {
        assert!(
            (l - r).abs() < 0.15,
            "{P2}: shared material ROI mismatch channel {c}: left={left1:?} right={right1:?}"
        );
    }

    run_blood(&sb, "s", SCRIPT_SHARED, false, &[arg_s("op", "reassign")], P2);
    assert_eq!(
        slot_names(&sb, "s", "Tile", P2),
        named(&["M2"]),
        "{P2}: tile reassigned to M2"
    );
    assert_eq!(
        slot_names(&sb, "s", "TileShared", P2),
        named(&["M2"]),
        "{P2}: instance shares data-linked slot table"
    );
    assert_eq!(
        slot_names(&sb, "s", "TileCopy", P2),
        named(&["M"]),
        "{P2}: duplicate keeps independent slot table"
    );

    let (_r2, info2) = render_cycles_exr(&sb, "s", "shared2.exr", 0, 32, 16, 1, P2);
    let (x0, y0, x1, y1) = LEFT_ROI;
    assert_dominant(
        P2,
        "post-reassign left ROI",
        exr_rgb_roi_mean(&info2, x0, y0, x1, y1),
        2,
    );
    let (x0, y0, x1, y1) = RIGHT_ROI;
    assert_dominant(
        P2,
        "post-reassign right ROI",
        exr_rgb_roi_mean(&info2, x0, y0, x1, y1),
        2,
    );
}

// ---------------------------------------------------------------------------
// P-BB-09D-S05-3: append / OOB reject / clear slot / clear all / save+reopen
// ---------------------------------------------------------------------------

#[test]
fn t09d_s05_slot_append_clear_clear_all_and_reopen_persists_face_materials() {
    let Some(_worker) = require_cycles(P3) else {
        return;
    };
    let sb = Sandbox::new("t09-s05-slots").unwrap();
    let setup = run_blood(&sb, "s", SCRIPT_SLOTS, true, &[arg_s("mode", "setup")], P3);
    let setup_out = blood_stdout(&setup);
    let faces_setup = tagged_u32s(setup_out, "FM", P3);
    assert_eq!(faces_setup.len(), 24, "{P3}: base faces {faces_setup:?}");
    assert!(faces_setup[..12].iter().all(|&m| m == 0), "{P3}: left slot 0");
    assert!(faces_setup[12..].iter().all(|&m| m == 1), "{P3}: right slot 1");
    assert_ne!(
        tagged_u32(setup_out, "OOB_SET", P3),
        0,
        "{P3}: set_material_slot past end must fail"
    );
    assert_ne!(
        tagged_u32(setup_out, "OOB_CLR", P3),
        0,
        "{P3}: clear_material_slot past end must fail"
    );
    assert_eq!(
        slot_names(&sb, "s", "Left", P3),
        named(&["Blue", "Red", "Green"]),
        "{P3}: slots after swap and append"
    );

    let (_pre_res, pre_info) = render_cycles_exr(&sb, "s", "slots_pre.exr", 0, 32, 16, 1, P3);
    let (x0, y0, x1, y1) = LEFT_ROI;
    let pre_left = exr_rgb_roi_mean(&pre_info, x0, y0, x1, y1);
    assert_dominant(P3, "pre-save left ROI", pre_left, 2);
    let (x0, y0, x1, y1) = RIGHT_ROI;
    let pre_right = exr_rgb_roi_mean(&pre_info, x0, y0, x1, y1);
    assert_dominant(P3, "pre-save right ROI", pre_right, 0);

    let blend = sb.path("slots.blend");
    let blend_s = blend.to_string_lossy().into_owned();
    rpc_ok(
        &sb,
        "s",
        "session.save",
        json!({ "path": blend_s, "copy": true }),
        P3,
    );
    reset_scene(&sb, "s", P3);
    rpc_ok(&sb, "s", "session.open", json!({ "path": blend_s }), P3);

    let inspect = run_blood(&sb, "s", SCRIPT_SLOTS, false, &[arg_s("mode", "inspect")], P3);
    let faces_reopen = tagged_u32s(blood_stdout(&inspect), "FM", P3);
    assert_eq!(
        faces_reopen, faces_setup,
        "{P3}: face_materials must persist across save/reopen"
    );
    assert_eq!(
        slot_names(&sb, "s", "Left", P3),
        named(&["Blue", "Red", "Green"]),
        "{P3}: slot table must persist across save/reopen"
    );

    let (_post_res, post_info) = render_cycles_exr(&sb, "s", "slots_post.exr", 0, 32, 16, 1, P3);
    let (x0, y0, x1, y1) = LEFT_ROI;
    let post_left = exr_rgb_roi_mean(&post_info, x0, y0, x1, y1);
    assert_dominant(P3, "post-reopen left ROI", post_left, 2);
    let (x0, y0, x1, y1) = RIGHT_ROI;
    let post_right = exr_rgb_roi_mean(&post_info, x0, y0, x1, y1);
    assert_dominant(P3, "post-reopen right ROI", post_right, 0);
    for (c, (a, b)) in pre_left.iter().zip(post_left.iter()).enumerate() {
        assert!(
            (a - b).abs() < 0.15,
            "{P3}: reopened left ROI changed channel {c}: pre={pre_left:?} post={post_left:?}"
        );
    }
    for (c, (a, b)) in pre_right.iter().zip(post_right.iter()).enumerate() {
        assert!(
            (a - b).abs() < 0.15,
            "{P3}: reopened right ROI changed channel {c}: pre={pre_right:?} post={post_right:?}"
        );
    }

    let cleared = run_blood(
        &sb,
        "s",
        SCRIPT_SLOTS,
        false,
        &[arg_s("mode", "clear_slot")],
        P3,
    );
    let faces_clear_slot = tagged_u32s(blood_stdout(&cleared), "FM", P3);
    assert_eq!(
        faces_clear_slot, faces_setup,
        "{P3}: clear_material_slot must not remap faces"
    );
    assert_eq!(
        slot_names(&sb, "s", "Left", P3),
        vec![Some("Blue".to_owned()), None, Some("Green".to_owned())],
        "{P3}: clear_material_slot(1) keeps slot count and blanks slot 1"
    );

    let all = run_blood(
        &sb,
        "s",
        SCRIPT_SLOTS,
        false,
        &[arg_s("mode", "clear_all")],
        P3,
    );
    let faces_all = tagged_u32s(blood_stdout(&all), "FM", P3);
    assert_eq!(faces_all.len(), 24, "{P3}: clear_all face count");
    assert!(
        faces_all.iter().all(|&m| m == 0),
        "{P3}: clear_materials must zero all face indices: {faces_all:?}"
    );
    assert_eq!(
        slot_names(&sb, "s", "Left", P3),
        Vec::<Option<String>>::new(),
        "{P3}: clear_materials removes every slot"
    );
}

// ---------------------------------------------------------------------------
// P-BB-09D-S05-4: join dedup, slot ordering, face-index remapping and validation
// ---------------------------------------------------------------------------

#[test]
fn t09d_s05_join_dedups_and_orders_material_slots_and_remaps_faces() {
    let sb = Sandbox::new("t09-s05-dedup").unwrap();
    let res = run_blood(&sb, "s", SCRIPT_DEDUP, true, &[], P4);
    let stdout = blood_stdout(&res);
    let faces = tagged_u32s(stdout, "FM", P4);
    assert_eq!(faces.len(), 48, "{P4}: joined 4 boxes face count: {faces:?}");
    assert!(
        faces[..12].iter().all(|&m| m == 0),
        "{P4}: target box faces must stay slot 0: {faces:?}"
    );
    assert!(
        faces[12..24].iter().all(|&m| m == 1),
        "{P4}: B faces must remap to slot 1: {faces:?}"
    );
    assert!(
        faces[24..36].iter().all(|&m| m == 2),
        "{P4}: C faces must remap to slot 2: {faces:?}"
    );
    assert!(
        faces[36..].iter().all(|&m| m == 0),
        "{P4}: D faces with duplicate material A must remap to slot 0: {faces:?}"
    );
    assert_eq!(
        slot_names(&sb, "s", "A", P4),
        named(&["A", "B", "C"]),
        "{P4}: merged slot order dedups duplicate A"
    );
    assert_ne!(
        tagged_u32(stdout, "SELF", P4),
        0,
        "{P4}: join target listed in others must fail"
    );
    assert_ne!(
        tagged_u32(stdout, "DUP", P4),
        0,
        "{P4}: join with duplicate others must fail"
    );
    assert_eq!(
        slot_names(&sb, "s", "E", P4),
        named(&["A"]),
        "{P4}: rejected join leaves E slots untouched"
    );
    assert_eq!(
        slot_names(&sb, "s", "F", P4),
        named(&["B"]),
        "{P4}: rejected join leaves F slots untouched"
    );

    let mi = inspect_mesh(&sb, "s", "A", P4);
    assert_eq!(mi["vertices"].as_u64(), Some(32), "{P4}: joined vertices {mi}");
    assert_eq!(mi["triangles"].as_u64(), Some(48), "{P4}: joined triangles {mi}");
    assert_eq!(
        mi["connected_components"].as_u64(),
        Some(4),
        "{P4}: joined components {mi}"
    );
    assert_eq!(mi["watertight"].as_bool(), Some(true), "{P4}: joined watertight {mi}");
    assert_eq!(mi["boundary_edges"].as_u64(), Some(0), "{P4}: boundary edges {mi}");
    assert_eq!(
        mi["non_manifold_edges"].as_u64(),
        Some(0),
        "{P4}: non-manifold edges {mi}"
    );
    let volume = mi["signed_volume"]
        .as_f64()
        .unwrap_or_else(|| panic!("{P4}: signed_volume missing: {mi}"));
    near(P4, "joined 4-box signed volume", volume, 4.0, 1e-3);
}

// ---------------------------------------------------------------------------
// P-BB-09D-S05-5: PBT over clear slot index / extra slots / swap / clear_all
// ---------------------------------------------------------------------------

#[test]
fn t09d_s05_slot_clear_and_reassign_property() {
    let sb = Sandbox::new("t09-s05-pbt").unwrap();
    bb_property(
        P5,
        8,
        gens::tuple((
            gens::u32_range(0..=4),
            gens::u32_range(0..=2),
            gens::bool(),
            gens::bool(),
        )),
        |_cx, (k, extra, swap, clear_all)| {
            let args = [
                arg_u("k", k),
                arg_u("extra", extra),
                arg_b("swap", swap),
                arg_b("clear_all", clear_all),
            ];
            let res = run_blood(&sb, "s", SCRIPT_PBT, true, &args, P5);
            let stdout = blood_stdout(&res);

            let base = tagged_u32s(stdout, "FMBASE", P5);
            assert_eq!(base.len(), 24, "{P5}: base faces {base:?}");
            assert!(
                base[..12].iter().all(|&m| m == 0),
                "{P5}: left faces slot 0: {base:?}"
            );
            assert!(
                base[12..].iter().all(|&m| m == 1),
                "{P5}: right faces slot 1: {base:?}"
            );

            let after = tagged_u32s(stdout, "FMA", P5);
            assert_eq!(
                after, base,
                "{P5}: clearing a slot must leave face_materials unchanged"
            );
            let clear_st = tagged_u32(stdout, "CLEARST", P5);

            let mut expected: Vec<Option<String>> = if swap {
                named(&["Blue", "Red"])
            } else {
                named(&["Red", "Blue"])
            };
            for i in 0..extra {
                expected.push(Some(format!("Extra{i}")));
            }
            let k_usize = k as usize;
            if clear_st == 0 {
                if k_usize < expected.len() {
                    expected[k_usize] = None;
                } else {
                    assert_eq!(
                        k_usize,
                        expected.len(),
                        "{P5}: clear_material_slot at len appends one empty slot"
                    );
                    expected.push(None);
                }
            } else {
                assert!(
                    k_usize > expected.len(),
                    "{P5}: clear_material_slot error only past end (k={k}, len={})",
                    expected.len()
                );
            }

            if clear_all {
                let all = tagged_u32s(stdout, "FMC", P5);
                assert_eq!(all.len(), 24, "{P5}: clear_all faces {all:?}");
                assert!(
                    all.iter().all(|&m| m == 0),
                    "{P5}: clear_materials zeroes every face index: {all:?}"
                );
                assert_eq!(
                    slot_names(&sb, "s", "Left", P5),
                    Vec::<Option<String>>::new(),
                    "{P5}: clear_materials leaves zero slots"
                );
            } else {
                assert_eq!(
                    slot_names(&sb, "s", "Left", P5),
                    expected,
                    "{P5}: slot table after clear_material_slot(k={k}, extra={extra}, swap={swap})"
                );
            }
        },
    )
    .check();
}