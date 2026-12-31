//! T06 deep, slice s05 — visibility lifecycle, hidden bounds/flags, deep
//! duplicate vs linked instance material-slot sharing, delete + name reuse +
//! orphan purge / save-reopen roundtrip, and CPU Workbench / Cycles EXR pixel
//! checks for hidden parents vs visible children.

use ba_tear_bb::bb_property;
use crate::common::{
    arg_f, arg_s, arg_u, assert_exr_finite, blood_stdout, exr_channel, exr_rgb_roi_mean,
    find_object, inspect_object, near, rpc_ok, run_blood, scene_names,
};
use ba_tear_bb::oracles::{ExrInfo, ImageStats, read_exr, read_image};
use ba_tear_bb::{Sandbox, require_cycles};
use serde_json::json;
use std::fs;
use tear_pbt::prelude::*;

fn stdout_field<'a>(out: &'a str, key: &str) -> &'a str {
    out.lines()
        .find_map(|line| line.strip_prefix(key))
        .unwrap_or_else(|| panic!("missing stdout field '{key}' in:\n{out}"))
}

fn round3(value: f32) -> f64 {
    (f64::from(value) * 1000.0).round() / 1000.0
}

fn changed_pixels(a: &ImageStats, b: &ImageStats, x0: u32, x1: u32, threshold: i32) -> usize {
    assert_eq!((a.width, a.height), (b.width, b.height), "image dims differ");
    let mut count = 0usize;
    for y in 0..a.height {
        for x in x0..x1 {
            let pa = a.pixel(x, y);
            let pb = b.pixel(x, y);
            let diff = (i32::from(pa[0]) - i32::from(pb[0]))
                .abs()
                .max((i32::from(pa[1]) - i32::from(pb[1])).abs())
                .max((i32::from(pa[2]) - i32::from(pb[2])).abs());
            if diff > threshold {
                count += 1;
            }
        }
    }
    count
}

fn half_alpha_coverage(info: &ExrInfo, x0: usize, x1: usize) -> usize {
    let samples = &exr_channel(info, "A").samples;
    let mut count = 0usize;
    for row in samples.chunks_exact(info.width) {
        for &v in &row[x0..x1] {
            if v > 0.5 {
                count += 1;
            }
        }
    }
    count
}

fn half_alpha_max(info: &ExrInfo, x0: usize, x1: usize) -> f32 {
    let samples = &exr_channel(info, "A").samples;
    let mut max = 0.0f32;
    for row in samples.chunks_exact(info.width) {
        for &v in &row[x0..x1] {
            if v > max {
                max = v;
            }
        }
    }
    max
}

const VIS_BOUNDS_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let ax = baku.arg_f32("ax", 0.0)
    let ay = baku.arg_f32("ay", 0.0)
    let bx = baku.arg_f32("bx", 0.0)
    let by = baku.arg_f32("by", 0.0)
    let cx = baku.arg_f32("cx", 0.0)
    let cy = baku.arg_f32("cy", 0.0)
    let h0 = baku.arg_u32("h0", 0u32)
    let h1 = baku.arg_u32("h1", 0u32)
    let h2 = baku.arg_u32("h2", 0u32)
    let a = s.box("A", 1.0, 1.0, 1.0)?.at(ax, ay, 0.0)?
    let b = s.box("B", 1.0, 1.0, 1.0)?.at(bx, by, 0.0)?
    let c = s.box("C", 1.0, 1.0, 1.0)?.at(cx, cy, 0.0)?
    let ha = h0 != 0u32
    let hb = h1 != 0u32
    let hc = h2 != 0u32
    if ha { let _ = a.set_hidden(true)? }
    if hb { let _ = b.set_hidden(true)? }
    if hc { let _ = c.set_hidden(true)? }
    assert a.is_hidden()? == ha
    assert b.is_hidden()? == hb
    assert c.is_hidden()? == hc
    let info = s.scene_info()?
    std.sys.Stdio.write_out(std.bytes.of_str("info=${info.object_count},${info.mesh_count}\n")) ?? ()
    match info.bounds {
        .Some(bb) => {
            let mn0 = bb.min[0]
            let mn1 = bb.min[1]
            let mn2 = bb.min[2]
            let mx0 = bb.max[0]
            let mx1 = bb.max[1]
            let mx2 = bb.max[2]
            std.sys.Stdio.write_out(std.bytes.of_str("bounds=${mn0},${mn1},${mn2},${mx0},${mx1},${mx2}\n")) ?? ()
        }
        .None => {
            std.sys.Stdio.write_out(std.bytes.of_str("bounds=none\n")) ?? ()
        }
    }
}
"#;

const DUP_MAT_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let paint = s.material("Paint", baku.pbr(0.8, 0.1, 0.1, 0.0, 0.5))?
    let other = s.material("Other", baku.pbr(0.1, 0.1, 0.8, 0.0, 0.5))?
    let o = s.box("Orig", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.0)?.mat(paint)?
    let _ = o.duplicate("Deep")?
    let _ = o.instance("Linked")?
    let collided = o.duplicate("Orig")?
    let cn = collided.name()?
    let mc1 = s.scene_info()?.material_count
    let mats1 = s.materials()?.len()
    let b0 = paint.get_base_color()?
    let g0 = b0[1]
    let _ = o.set_material_slot(0u32, other)?
    let _ = paint.set_base_color(0.0, 1.0, 0.0)?
    let b1 = paint.get_base_color()?
    let g1 = b1[1]
    std.sys.Stdio.write_out(std.bytes.of_str("mats=${mats1},${mc1}\n")) ?? ()
    std.sys.Stdio.write_out(std.bytes.of_str("green=${g0},${g1}\n")) ?? ()
    std.sys.Stdio.write_out(std.bytes.of_str("cname=${cn}\n")) ?? ()
}
"#;

const ORPHAN_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let paint = s.material("Paint", baku.pbr(0.8, 0.1, 0.1, 0.0, 0.5))?
    let orphan = s.material("OrphanMat", baku.pbr(0.2, 0.2, 0.2, 0.0, 0.5))?
    let tempmat = s.material("TempMat", baku.pbr(0.3, 0.2, 0.1, 0.0, 0.5))?
    let _ = orphan
    let keep = s.box("Keep", 1.0, 1.0, 1.0)?.mat(paint)?
    let _ = keep
    let temp = s.box("Temp", 1.0, 1.0, 1.0)?.mat(tempmat)?
    temp.delete()?
    let found_temp = s.find_object("Temp")?
    let temp_exists = match found_temp { .Some(_) => 1u32, .None => 0u32 }
    let x = s.box("Reuse", 1.0, 1.0, 1.0)?
    x.delete()?
    let y = s.box("Reuse", 1.0, 1.0, 1.0)?
    let yname = y.name()?
    let src = s.box("Src", 1.0, 1.0, 1.0)?
    let _ = src.instance("Inst")?
    src.delete()?
    let inst = s.object("Inst")?
    let inst_verts = inst.mesh_counts()?.verts
    inst.delete()?
    let before = s.scene_info()?
    let mats_len = s.materials()?.len()
    let orphans_path = baku.arg_str("orphans_path", "orphans.blend")
    s.save_blend_current(orphans_path)?
    let removed1 = s.purge_orphans()?
    let removed2 = s.purge_orphans()?
    let after = s.scene_info()?
    let mats_after = s.materials()?.len()
    let pm = s.try_material("Paint")?
    let om = s.try_material("OrphanMat")?
    let tm = s.try_material("TempMat")?
    let has_paint = match pm { .Some(_) => 1u32, .None => 0u32 }
    let has_orphan = match om { .Some(_) => 1u32, .None => 0u32 }
    let has_temp = match tm { .Some(_) => 1u32, .None => 0u32 }
    let purged_path = baku.arg_str("purged_path", "purged.blend")
    s.save_blend_current(purged_path)?
    std.sys.Stdio.write_out(std.bytes.of_str("state=${temp_exists} ${yname} ${inst_verts}\n")) ?? ()
    std.sys.Stdio.write_out(std.bytes.of_str("before=${before.object_count},${before.mesh_count},${before.material_count},${mats_len}\n")) ?? ()
    std.sys.Stdio.write_out(std.bytes.of_str("purge=${removed1},${removed2},${after.object_count},${after.mesh_count},${after.material_count},${mats_after},${has_paint},${has_orphan},${has_temp}\n")) ?? ()
}
"#;

const WORKBENCH_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let base = baku.arg_str("base", "wb_base.png")
    let phide = baku.arg_str("phide", "wb_phide.png")
    let chide = baku.arg_str("chide", "wb_chide.png")
    let both = baku.arg_str("both", "wb_both.png")
    let shown = baku.arg_str("shown", "wb_shown.png")
    s.frame_range(1i32, 1i32)?
    s.sky(0.02, 0.02, 0.03)?
    let pmat = s.material("PMat", baku.pbr(0.8, 0.1, 0.1, 0.0, 0.5))?
    let cmat = s.material("CMat", baku.pbr(0.1, 0.2, 0.8, 0.0, 0.5))?
    let p = s.box("Parent", 0.8, 0.8, 0.8)?.at(-1.2, 0.0, 0.5)?.mat(pmat)?
    let c = s.box("Child", 0.8, 0.8, 0.8)?.at(2.4, 0.0, 0.0)?.mat(cmat)?
    let _ = c.parent(p)?
    s.shot(baku.Shot { frame: 1u32, name: "Main", camera: baku.camera(35.0).at(0.0, -6.0, 1.0).look_at(0.0, 0.0, 0.5) })?
    s.frame(1u32)?
    s.render(baku.Film { width: 48u32, height: 48u32, samples: 1u32, device: "CPU", engine: "WORKBENCH" }, base, 1u32)?
    let _ = p.set_hidden(true)?
    s.render(baku.Film { width: 48u32, height: 48u32, samples: 1u32, device: "CPU", engine: "WORKBENCH" }, phide, 1u32)?
    p.show()?
    let _ = c.set_hidden(true)?
    s.render(baku.Film { width: 48u32, height: 48u32, samples: 1u32, device: "CPU", engine: "WORKBENCH" }, chide, 1u32)?
    let _ = p.set_hidden(true)?
    s.render(baku.Film { width: 48u32, height: 48u32, samples: 1u32, device: "CPU", engine: "WORKBENCH" }, both, 1u32)?
    p.show()?
    c.show()?
    s.render(baku.Film { width: 48u32, height: 48u32, samples: 1u32, device: "CPU", engine: "WORKBENCH" }, shown, 1u32)?
}
"#;

const CYCLES_EXR_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let base = baku.arg_str("base", "cy_base.exr")
    let phide = baku.arg_str("phide", "cy_phide.exr")
    let both = baku.arg_str("both", "cy_both.exr")
    let shown = baku.arg_str("shown", "cy_shown.exr")
    s.frame_range(1i32, 1i32)?
    s.sky(0.0, 0.0, 0.0)?
    s.render_engine("CYCLES")?
    let glow = s.material("Glow", baku.pbr(0.8, 0.1, 0.05, 0.0, 0.5).emit(1.0, 0.1, 0.05, 5.0))?
    let p = s.box("Parent", 0.8, 0.8, 0.8)?.at(-1.2, 0.0, 0.5)?.mat(glow)?
    let c = s.box("Child", 0.8, 0.8, 0.8)?.at(2.4, 0.0, 0.0)?.mat(glow)?
    let _ = c.parent(p)?
    s.shot(baku.Shot { frame: 1u32, name: "Main", camera: baku.camera(35.0).at(0.0, -6.0, 1.0).look_at(0.0, 0.0, 0.5) })?
    s.frame(1u32)?
    s.render_exr(baku.Film { width: 32u32, height: 32u32, samples: 1u32, device: "CPU", engine: "CYCLES", denoise: false }, 1u32, baku.ExrOptions { passes: "beauty", denoise: false, transparent_film: true }, base)?
    let _ = p.set_hidden(true)?
    s.render_exr(baku.Film { width: 32u32, height: 32u32, samples: 1u32, device: "CPU", engine: "CYCLES", denoise: false }, 1u32, baku.ExrOptions { passes: "beauty", denoise: false, transparent_film: true }, phide)?
    let _ = c.set_hidden(true)?
    s.render_exr(baku.Film { width: 32u32, height: 32u32, samples: 1u32, device: "CPU", engine: "CYCLES", denoise: false }, 1u32, baku.ExrOptions { passes: "beauty", denoise: false, transparent_film: true }, both)?
    p.show()?
    c.show()?
    s.render_exr(baku.Film { width: 32u32, height: 32u32, samples: 1u32, device: "CPU", engine: "CYCLES", denoise: false }, 1u32, baku.ExrOptions { passes: "beauty", denoise: false, transparent_film: true }, shown)?
}
"#;

// ---------------------------------------------------------------------------
// P-BB-06D-S05-1: hidden bounds / flags PBT
// ---------------------------------------------------------------------------

#[test]
fn t06d_s05_pbt_hidden_bounds_flags() {
    let prop = "P-BB-06D-S05-1";
    let sb = Sandbox::new("t06-s05-1").expect("sandbox");
    let pos = || {
        gens::tuple((
            gens::f32_range(-2.0..=2.0),
            gens::f32_range(-2.0..=2.0),
        ))
    };
    bb_property(
        prop,
        8,
        gens::tuple((
            gens::tuple((pos(), pos(), pos())),
            gens::tuple((
                gens::u32_range(0..=1),
                gens::u32_range(0..=1),
                gens::u32_range(0..=1),
            )),
        )),
        |_cx, ((pa, pb, pc), (h0, h1, h2))| {
            let positions = [
                [round3(pa.0), round3(pa.1)],
                [round3(pb.0), round3(pb.1)],
                [round3(pc.0), round3(pc.1)],
            ];
            let hidden = [h0 != 0, h1 != 0, h2 != 0];
            let args = [
                arg_f("ax", positions[0][0]),
                arg_f("ay", positions[0][1]),
                arg_f("bx", positions[1][0]),
                arg_f("by", positions[1][1]),
                arg_f("cx", positions[2][0]),
                arg_f("cy", positions[2][1]),
                arg_u("h0", h0),
                arg_u("h1", h1),
                arg_u("h2", h2),
            ];
            let res = run_blood(&sb, "s", VIS_BOUNDS_BLOOD, true, &args, prop);
            let out = blood_stdout(&res);
            assert_eq!(
                stdout_field(out, "info=").trim(),
                "3,3",
                "{prop}: hidden objects must remain counted in scene_info"
            );
            let mut any_visible = false;
            let mut min_x = f64::INFINITY;
            let mut max_x = f64::NEG_INFINITY;
            let mut min_y = f64::INFINITY;
            let mut max_y = f64::NEG_INFINITY;
            for (p, &hid) in positions.iter().zip(hidden.iter()) {
                if hid {
                    continue;
                }
                any_visible = true;
                min_x = min_x.min(p[0] - 0.5);
                max_x = max_x.max(p[0] + 0.5);
                min_y = min_y.min(p[1] - 0.5);
                max_y = max_y.max(p[1] + 0.5);
            }
            let bounds = stdout_field(out, "bounds=").trim();
            if !any_visible {
                assert_eq!(bounds, "none", "{prop}: all hidden => scene_info bounds None");
            } else {
                let vals: Vec<f64> = bounds
                    .split(',')
                    .map(|v| v.parse::<f64>().expect("bounds number"))
                    .collect();
                assert_eq!(vals.len(), 6, "{prop}: bounds line '{bounds}'");
                near(prop, "bounds.min.x", vals[0], min_x, 2e-3);
                near(prop, "bounds.min.y", vals[1], min_y, 2e-3);
                near(prop, "bounds.min.z", vals[2], -0.5, 2e-3);
                near(prop, "bounds.max.x", vals[3], max_x, 2e-3);
                near(prop, "bounds.max.y", vals[4], max_y, 2e-3);
                near(prop, "bounds.max.z", vals[5], 0.5, 2e-3);
            }
            let insp = rpc_ok(
                &sb,
                "s",
                "scene.inspect",
                json!({"detail": true, "include_bounds": true}),
                prop,
            );
            assert_eq!(insp["objects_total"].as_i64(), Some(3), "{prop}: objects_total");
            for (name, hid) in [("A", hidden[0]), ("B", hidden[1]), ("C", hidden[2])] {
                let row = find_object(&insp["objects"], name);
                assert_eq!(
                    row["hide_render"].as_bool(),
                    Some(hid),
                    "{prop}: {name} hide_render"
                );
                assert_eq!(
                    row["hide_viewport"].as_bool(),
                    Some(hid),
                    "{prop}: {name} hide_viewport"
                );
            }
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-06D-S05-2: duplicate vs instance material-slot sharing and names
// ---------------------------------------------------------------------------

#[test]
fn t06d_s05_duplicate_instance_material_slots() {
    let prop = "P-BB-06D-S05-2";
    let sb = Sandbox::new("t06-s05-2").expect("sandbox");
    let res = run_blood(&sb, "s", DUP_MAT_BLOOD, true, &[], prop);
    let out = blood_stdout(&res);
    let mats = stdout_field(out, "mats=").trim().split(',').collect::<Vec<_>>();
    assert_eq!(mats, vec!["2", "2"], "{prop}: no material datablocks copied");
    let green = stdout_field(out, "green=")
        .trim()
        .split(',')
        .map(|v| v.parse::<f64>().expect("green number"))
        .collect::<Vec<_>>();
    assert_eq!(green.len(), 2, "{prop}: green line");
    near(prop, "Painting green before edit", green[0], 0.1, 0.05);
    near(prop, "Painting green after edit", green[1], 1.0, 0.05);
    assert_eq!(
        stdout_field(out, "cname=").trim(),
        "Orig.001",
        "{prop}: duplicate name collision uses .001 suffix"
    );
    let mut names = scene_names(&sb, "s", prop);
    names.sort();
    let names_ref: Vec<&str> = names.iter().map(String::as_str).collect();
    assert_eq!(names_ref, vec!["Deep", "Linked", "Orig", "Orig.001"]);
    let insp = rpc_ok(&sb, "s", "scene.inspect", json!({"detail": true}), prop);
    assert_eq!(insp["objects_total"].as_i64(), Some(4), "{prop}: objects_total");
    for (name, expected) in [
        ("Orig", "Other"),
        ("Linked", "Other"),
        ("Deep", "Paint"),
        ("Orig.001", "Paint"),
    ] {
        let detail = inspect_object(&sb, "s", name, prop);
        assert_eq!(
            detail["materials"],
            json!([expected]),
            "{prop}: {name} material slots after DATA-linked edit"
        );
    }
}

// ---------------------------------------------------------------------------
// P-BB-06D-S05-3: delete, name reuse, orphan purge and save/reopen omission
// ---------------------------------------------------------------------------

#[test]
fn t06d_s05_delete_name_reuse_orphans_purge() {
    let prop = "P-BB-06D-S05-3";
    let sb = Sandbox::new("t06-s05-3").expect("sandbox");
    let orphans_blend = sb.path("orphans.blend");
    let purged_blend = sb.path("purged.blend");
    let _ = fs::remove_file(&orphans_blend);
    let _ = fs::remove_file(&purged_blend);
    let orphans_str = orphans_blend.to_string_lossy().into_owned();
    let purged_str = purged_blend.to_string_lossy().into_owned();
    let args = [
        arg_s("orphans_path", &orphans_str),
        arg_s("purged_path", &purged_str),
    ];
    let res = run_blood(&sb, "s", ORPHAN_BLOOD, true, &args, prop);
    let out = blood_stdout(&res);
    let state = stdout_field(out, "state=").split_whitespace().collect::<Vec<_>>();
    assert_eq!(state.len(), 3, "{prop}: state line");
    assert_eq!(state[0], "0", "{prop}: Temp must be gone after delete");
    assert_eq!(state[1], "Reuse", "{prop}: freed name reused exactly");
    assert_eq!(state[2], "8", "{prop}: linked instance keeps mesh after source delete");
    let before = stdout_field(out, "before=")
        .trim()
        .split(',')
        .map(|v| v.parse::<u64>().expect("before number"))
        .collect::<Vec<_>>();
    assert_eq!(
        before,
        vec![2, 2, 3, 3],
        "{prop}: live session before purge has 2 mesh objects (scene_info.mesh_count counts mesh objects, not datablocks) and 3 materials"
    );
    let purge = stdout_field(out, "purge=")
        .trim()
        .split(',')
        .map(|v| v.parse::<u64>().expect("purge number"))
        .collect::<Vec<_>>();
    assert_eq!(purge.len(), 9, "{prop}: purge line");
    assert!(purge[0] >= 2, "{prop}: first purge removed orphan datablocks");
    assert_eq!(purge[1], 0, "{prop}: second purge is idempotent");
    assert_eq!(
        &purge[2..],
        &[2u64, 2, 1, 1, 1, 0, 0][..],
        "{prop}: after purge state"
    );
    for blend in [&orphans_blend, &purged_blend] {
        assert!(
            fs::metadata(blend).map(|m| m.len() > 0).unwrap_or(false),
            "{prop}: saved blend {} must be non-empty",
            blend.display()
        );
    }
    // Scene.save_blend_current writes the document as it stands (an exact save), so the
    // blend saved before purge still carries OrphanMat and TempMat; purge_orphans drops them
    // from the live scene and the later saved blend omits them.
    for (session, blend, label, expected_materials) in [
        ("o", &orphans_blend, "orphans", 3usize),
        ("p", &purged_blend, "purged", 1usize),
    ] {
        let path = blend.to_string_lossy().into_owned();
        let opened = rpc_ok(&sb, session, "session.open", json!({"path": path}), prop);
        assert_eq!(
            opened["object_count"].as_i64(),
            Some(2),
            "{prop}: {label} reopened object_count"
        );
        let insp = rpc_ok(&sb, session, "scene.inspect", json!({"detail": true}), prop);
        assert_eq!(insp["objects_total"].as_i64(), Some(2), "{prop}: {label} objects_total");
        assert_eq!(
            insp["materials"].as_array().map(Vec::len),
            Some(expected_materials),
            "{prop}: {label} saved blend material datablocks"
        );
        let mut names = scene_names(&sb, session, prop);
        names.sort();
        let names_ref: Vec<&str> = names.iter().map(String::as_str).collect();
        assert_eq!(names_ref, vec!["Keep", "Reuse"], "{prop}: {label} names");
        let keep_detail = inspect_object(&sb, session, "Keep", prop);
        assert_eq!(keep_detail["materials"], json!(["Paint"]), "{prop}: {label} Keep material");
        let reuse_detail = inspect_object(&sb, session, "Reuse", prop);
        assert_eq!(reuse_detail["materials"], json!([]), "{prop}: {label} Reuse material");
    }
}

// ---------------------------------------------------------------------------
// P-BB-06D-S05-4: CPU Workbench visibility ROI pixels
// ---------------------------------------------------------------------------

#[test]
fn t06d_s05_workbench_cpu_parent_child_visibility() {
    let prop = "P-BB-06D-S05-4";
    let sb = Sandbox::new("t06-s05-4").expect("sandbox");
    let path_arg = |key: &str, name: &str| arg_s(key, &sb.path(name).to_string_lossy());
    let args = [
        path_arg("base", "wb_base.png"),
        path_arg("phide", "wb_phide.png"),
        path_arg("chide", "wb_chide.png"),
        path_arg("both", "wb_both.png"),
        path_arg("shown", "wb_shown.png"),
    ];
    let _ = run_blood(&sb, "s", WORKBENCH_BLOOD, true, &args, prop);
    let load = |name: &str| {
        let path = sb.path(name);
        read_image(&path).unwrap_or_else(|e| panic!("{prop}: read_image {}: {e:#}", path.display()))
    };
    let base = load("wb_base.png");
    let phide = load("wb_phide.png");
    let chide = load("wb_chide.png");
    let both = load("wb_both.png");
    let shown = load("wb_shown.png");
    for (label, img) in [
        ("base", &base),
        ("phide", &phide),
        ("chide", &chide),
        ("both", &both),
        ("shown", &shown),
    ] {
        assert_eq!((img.width, img.height), (48, 48), "{prop}: {label} dimensions");
    }
    assert!(
        base.non_black_frac > 0.005,
        "{prop}: baseline Workbench frame must contain visible geometry"
    );
    let restore = changed_pixels(&shown, &base, 0, 48, 8);
    assert!(
        restore <= 2,
        "{prop}: showing both objects must restore baseline pixels (changed {restore})"
    );
    let phide_left = changed_pixels(&phide, &base, 0, 24, 8);
    let phide_right = changed_pixels(&phide, &base, 24, 48, 8);
    assert!(
        phide_left >= 10,
        "{prop}: hiding parent must remove parent pixels on left half (changed {phide_left})"
    );
    assert!(
        phide_right <= 2,
        "{prop}: hiding parent must not change visible child pixels on right half (changed {phide_right})"
    );
    let chide_left = changed_pixels(&chide, &base, 0, 24, 8);
    let chide_right = changed_pixels(&chide, &base, 24, 48, 8);
    assert!(
        chide_right >= 10,
        "{prop}: hiding child must remove child pixels on right half (changed {chide_right})"
    );
    assert!(
        chide_left <= 2,
        "{prop}: hiding child must not change visible parent pixels on left half (changed {chide_left})"
    );
    let both_left = changed_pixels(&both, &base, 0, 24, 8);
    let both_right = changed_pixels(&both, &base, 24, 48, 8);
    assert!(
        both_left >= 10 && both_right >= 10,
        "{prop}: hiding both must change both halves (left {both_left}, right {both_right})"
    );
}

// ---------------------------------------------------------------------------
// P-BB-06D-S05-5: Cycles CPU EXR alpha/pixels for parent-hidden child-visible
// ---------------------------------------------------------------------------

#[test]
fn t06d_s05_cycles_cpu_exr_parent_child_alpha() {
    let prop = "P-BB-06D-S05-5";
    let Some(_worker) = require_cycles(prop) else {
        return;
    };
    let sb = Sandbox::new("t06-s05-5").expect("sandbox");
    let path_arg = |key: &str, name: &str| arg_s(key, &sb.path(name).to_string_lossy());
    let args = [
        path_arg("base", "cy_base.exr"),
        path_arg("phide", "cy_phide.exr"),
        path_arg("both", "cy_both.exr"),
        path_arg("shown", "cy_shown.exr"),
    ];
    let _ = run_blood(&sb, "s", CYCLES_EXR_BLOOD, true, &args, prop);
    let load = |name: &str| {
        let path = sb.path(name);
        read_exr(&path).unwrap_or_else(|e| panic!("{prop}: read_exr {}: {e:#}", path.display()))
    };
    let base = load("cy_base.exr");
    let phide = load("cy_phide.exr");
    let both = load("cy_both.exr");
    let shown = load("cy_shown.exr");
    for (label, info) in [
        ("base", &base),
        ("phide", &phide),
        ("both", &both),
        ("shown", &shown),
    ] {
        assert_eq!(
            (info.width, info.height),
            (32, 32),
            "{prop}: {label} EXR dimensions"
        );
        assert_exr_finite(info, prop);
        for leaf in ["A", "R", "G", "B"] {
            let _ = exr_channel(info, leaf);
        }
    }
    let base_left_cov = half_alpha_coverage(&base, 0, 16);
    let base_right_cov = half_alpha_coverage(&base, 16, 32);
    let base_right_r = exr_rgb_roi_mean(&base, 16, 0, 32, 32)[0];
    assert!(base_left_cov >= 5, "{prop}: baseline left alpha coverage {base_left_cov}");
    assert!(base_right_cov >= 5, "{prop}: baseline right alpha coverage {base_right_cov}");
    assert!(
        exr_rgb_roi_mean(&base, 0, 0, 16, 32)[0] > 0.05,
        "{prop}: baseline left emission"
    );
    assert!(base_right_r > 0.05, "{prop}: baseline right emission");
    assert_eq!(
        half_alpha_coverage(&phide, 0, 16),
        0,
        "{prop}: hidden parent leaves zero alpha coverage on left half"
    );
    assert!(
        half_alpha_max(&phide, 0, 16) <= 1e-4,
        "{prop}: hidden parent leaves zero alpha on left half"
    );
    assert!(
        exr_rgb_roi_mean(&phide, 0, 0, 16, 32)[0] <= 1e-4,
        "{prop}: hidden parent leaves zero emission on left half"
    );
    let phide_right_cov = half_alpha_coverage(&phide, 16, 32);
    assert!(
        (phide_right_cov as i64 - base_right_cov as i64).abs() <= 1,
        "{prop}: parent hidden preserves child alpha coverage ({} vs {base_right_cov})",
        phide_right_cov
    );
    let phide_right_r = exr_rgb_roi_mean(&phide, 16, 0, 32, 32)[0];
    let tol = (0.05 * base_right_r.abs()).max(0.02);
    assert!(
        (phide_right_r - base_right_r).abs() <= tol,
        "{prop}: parent hidden preserves child emission ({phide_right_r} vs {base_right_r})"
    );
    assert!(
        exr_channel(&both, "A").max <= 1e-4,
        "{prop}: both hidden leaves zero alpha"
    );
    for leaf in ["R", "G", "B"] {
        assert!(
            exr_channel(&both, leaf).max <= 1e-4,
            "{prop}: both hidden leaves black beauty channel {leaf}"
        );
    }
    let shown_left_cov = half_alpha_coverage(&shown, 0, 16);
    let shown_right_cov = half_alpha_coverage(&shown, 16, 32);
    assert!(
        (shown_left_cov as i64 - base_left_cov as i64).abs() <= 1,
        "{prop}: shown left alpha coverage restored ({shown_left_cov} vs {base_left_cov})"
    );
    assert!(
        (shown_right_cov as i64 - base_right_cov as i64).abs() <= 1,
        "{prop}: shown right alpha coverage restored ({shown_right_cov} vs {base_right_cov})"
    );
    let shown_left_r = exr_rgb_roi_mean(&shown, 0, 0, 16, 32)[0];
    let base_left_r = exr_rgb_roi_mean(&base, 0, 0, 16, 32)[0];
    let tol_left = (0.05 * base_left_r.abs()).max(0.02);
    assert!(
        (shown_left_r - base_left_r).abs() <= tol_left,
        "{prop}: shown left emission restored ({shown_left_r} vs {base_left_r})"
    );
    let shown_right_r = exr_rgb_roi_mean(&shown, 16, 0, 32, 32)[0];
    assert!(
        (shown_right_r - base_right_r).abs() <= tol,
        "{prop}: shown right emission restored ({shown_right_r} vs {base_right_r})"
    );
}
