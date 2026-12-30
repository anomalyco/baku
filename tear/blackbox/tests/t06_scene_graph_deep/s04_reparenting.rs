//! T06 deep scene-graph suite, section 04: reparenting, unparenting,
//! subtree moves under rotated/non-uniformly scaled parents, parent deletion,
//! bone-parent -> object reparent isolation, and save/reopen persistence of the
//! identity parent-inverse composition `world = parent_world * local`.

use ba_tear_bb::bb_property;
use ba_tear_bb::{CmdOut, Sandbox};
use glam::{DMat4, DVec3};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use tear_pbt::prelude::*;

use crate::common::{
    arg_f, arg_s, dmat4_near, dist3, find_object, frame_row, inspect_object,
    json_mat4_row_major, json_vec3, local_trs_dmat4, rpc_err_code, rpc_ok, run_blood,
    run_blood_err, scene_names, vec3_near, write_rig_seed_glb,
};

type Trs = ([f64; 3], [f64; 3], [f64; 3]);
type RawTrs = ((f32, f32, f32), (f32, f32, f32), (f32, f32, f32));

// ---------------------------------------------------------------------------
// Constant Blood scripts (compiled once per test and keyed by source hash).
// ---------------------------------------------------------------------------

const BUILD_PQSD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let p0 = baku.arg_f32("p0", 0.0)
    let p1 = baku.arg_f32("p1", 0.0)
    let p2 = baku.arg_f32("p2", 0.0)
    let p3 = baku.arg_f32("p3", 0.0)
    let p4 = baku.arg_f32("p4", 0.0)
    let p5 = baku.arg_f32("p5", 0.0)
    let p6 = baku.arg_f32("p6", 0.5)
    let p7 = baku.arg_f32("p7", 0.5)
    let p8 = baku.arg_f32("p8", 0.5)
    let q0 = baku.arg_f32("q0", 0.0)
    let q1 = baku.arg_f32("q1", 0.0)
    let q2 = baku.arg_f32("q2", 0.0)
    let q3 = baku.arg_f32("q3", 0.0)
    let q4 = baku.arg_f32("q4", 0.0)
    let q5 = baku.arg_f32("q5", 0.0)
    let q6 = baku.arg_f32("q6", 0.5)
    let q7 = baku.arg_f32("q7", 0.5)
    let q8 = baku.arg_f32("q8", 0.5)
    let s0 = baku.arg_f32("s0", 0.0)
    let s1 = baku.arg_f32("s1", 0.0)
    let s2 = baku.arg_f32("s2", 0.0)
    let s3 = baku.arg_f32("s3", 0.0)
    let s4 = baku.arg_f32("s4", 0.0)
    let s5 = baku.arg_f32("s5", 0.0)
    let s6 = baku.arg_f32("s6", 0.5)
    let s7 = baku.arg_f32("s7", 0.5)
    let s8 = baku.arg_f32("s8", 0.5)
    let d0 = baku.arg_f32("d0", 0.0)
    let d1 = baku.arg_f32("d1", 0.0)
    let d2 = baku.arg_f32("d2", 0.0)
    let d3 = baku.arg_f32("d3", 0.0)
    let d4 = baku.arg_f32("d4", 0.0)
    let d5 = baku.arg_f32("d5", 0.0)
    let d6 = baku.arg_f32("d6", 0.5)
    let d7 = baku.arg_f32("d7", 0.5)
    let d8 = baku.arg_f32("d8", 0.5)
    let p = s.box("P", 1.0, 1.0, 1.0)?.at(p0, p1, p2)?.rot(p3, p4, p5)?.scale(p6, p7, p8)?
    let q = s.box("Q", 1.0, 1.0, 1.0)?.at(q0, q1, q2)?.rot(q3, q4, q5)?.scale(q6, q7, q8)?
    let sv = s.box("S", 1.0, 1.0, 1.0)?.at(s0, s1, s2)?.rot(s3, s4, s5)?.scale(s6, s7, s8)?
    let d = s.box("D", 1.0, 1.0, 1.0)?.at(d0, d1, d2)?.rot(d3, d4, d5)?.scale(d6, d7, d8)?
    let _ = sv.parent(p)?
    let _ = d.parent(sv)?
}
"#;

const MOVE_PQSD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let p0 = baku.arg_f32("p0", 0.0)
    let p1 = baku.arg_f32("p1", 0.0)
    let p2 = baku.arg_f32("p2", 0.0)
    let p3 = baku.arg_f32("p3", 0.0)
    let p4 = baku.arg_f32("p4", 0.0)
    let p5 = baku.arg_f32("p5", 0.0)
    let p6 = baku.arg_f32("p6", 0.5)
    let p7 = baku.arg_f32("p7", 0.5)
    let p8 = baku.arg_f32("p8", 0.5)
    let q0 = baku.arg_f32("q0", 0.0)
    let q1 = baku.arg_f32("q1", 0.0)
    let q2 = baku.arg_f32("q2", 0.0)
    let q3 = baku.arg_f32("q3", 0.0)
    let q4 = baku.arg_f32("q4", 0.0)
    let q5 = baku.arg_f32("q5", 0.0)
    let q6 = baku.arg_f32("q6", 0.5)
    let q7 = baku.arg_f32("q7", 0.5)
    let q8 = baku.arg_f32("q8", 0.5)
    let s0 = baku.arg_f32("s0", 0.0)
    let s1 = baku.arg_f32("s1", 0.0)
    let s2 = baku.arg_f32("s2", 0.0)
    let s3 = baku.arg_f32("s3", 0.0)
    let s4 = baku.arg_f32("s4", 0.0)
    let s5 = baku.arg_f32("s5", 0.0)
    let s6 = baku.arg_f32("s6", 0.5)
    let s7 = baku.arg_f32("s7", 0.5)
    let s8 = baku.arg_f32("s8", 0.5)
    let d0 = baku.arg_f32("d0", 0.0)
    let d1 = baku.arg_f32("d1", 0.0)
    let d2 = baku.arg_f32("d2", 0.0)
    let d3 = baku.arg_f32("d3", 0.0)
    let d4 = baku.arg_f32("d4", 0.0)
    let d5 = baku.arg_f32("d5", 0.0)
    let d6 = baku.arg_f32("d6", 0.5)
    let d7 = baku.arg_f32("d7", 0.5)
    let d8 = baku.arg_f32("d8", 0.5)
    let dx = baku.arg_f32("dx", 0.0)
    let dy = baku.arg_f32("dy", 0.0)
    let dz = baku.arg_f32("dz", 0.0)
    let ex = baku.arg_f32("ex", 0.0)
    let ey = baku.arg_f32("ey", 0.0)
    let ez = baku.arg_f32("ez", 0.0)
    let _ = s.box("P", 1.0, 1.0, 1.0)?.at(p0, p1, p2)?.rot(p3, p4, p5)?.scale(p6, p7, p8)?
    let q = s.box("Q", 1.0, 1.0, 1.0)?.at(q0, q1, q2)?.rot(q3, q4, q5)?.scale(q6, q7, q8)?
    let sv = s.box("S", 1.0, 1.0, 1.0)?.at(s0, s1, s2)?.rot(s3, s4, s5)?.scale(s6, s7, s8)?
    let d = s.box("D", 1.0, 1.0, 1.0)?.at(d0, d1, d2)?.rot(d3, d4, d5)?.scale(d6, d7, d8)?
    let _ = sv.parent(q)?
    let _ = d.parent(sv)?
    let _ = sv.move_by(dx, dy, dz)?
    let _ = d.move_by(ex, ey, ez)?
}
"#;

const REPARENT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let cname = baku.arg_str("child", "S")
    let pname = baku.arg_str("parent", "Q")
    let child = s.object(cname)?
    let par = s.object(pname)?
    let _ = child.parent(par)?
}
"#;

const UNPARENT_OBJECT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let name = baku.arg_str("name", "S")
    let o = s.object(name)?
    let _ = o.unparent()?
}
"#;

const DELETE_OBJECT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let name = baku.arg_str("name", "A")
    let o = s.object(name)?
    o.delete()?
}
"#;

const MOVE_BY: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let name = baku.arg_str("name", "S")
    let dx = baku.arg_f32("dx", 0.0)
    let dy = baku.arg_f32("dy", 0.0)
    let dz = baku.arg_f32("dz", 0.0)
    let o = s.object(name)?
    let _ = o.move_by(dx, dy, dz)?
}
"#;

const BUILD_ABCDE: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let a = s.box("A", 1.0, 1.0, 1.0)?.at(0.5, -0.25, 0.75)?.rot(0.25, -0.35, 0.55)?.scale(1.5, 0.7, 2.0)?
    let b = s.box("B", 1.0, 1.0, 1.0)?.at(0.4, 0.2, -0.1)?.rot(0.1, 0.2, -0.4)?.scale(0.8, 1.2, 0.9)?
    let c = s.box("C", 1.0, 1.0, 1.0)?.at(-0.3, 0.6, 0.2)?.rot(-0.5, 0.1, 0.3)?.scale(1.1, 0.6, 1.4)?
    let d = s.box("D", 1.0, 1.0, 1.0)?.at(0.2, -0.4, 0.3)?.rot(0.4, -0.2, 0.6)?.scale(0.5, 1.5, 1.3)?
    let e = s.box("E", 1.0, 1.0, 1.0)?.at(0.1, 0.1, 0.4)?.rot(-0.3, 0.5, -0.1)?.scale(1.3, 0.9, 0.7)?
    let _ = b.parent(a)?
    let _ = c.parent(a)?
    let _ = d.parent(b)?
    let _ = e.parent(c)?
}
"#;

const BUILD_SAVE: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let out = baku.arg_str("out", "t06s04_roundtrip.blend")
    let p = s.box("P", 1.0, 1.0, 1.0)?.at(1.0, -0.5, 0.25)?.rot(0.3, -0.4, 0.7)?.scale(1.6, 0.6, 1.9)?
    let q = s.box("Q", 1.0, 1.0, 1.0)?.at(-0.75, 0.4, 1.2)?.rot(-0.5, 0.25, 0.9)?.scale(0.7, 1.8, 0.55)?
    let sv = s.box("S", 1.0, 1.0, 1.0)?.at(0.4, 0.8, -0.2)?.rot(0.2, 0.5, -0.3)?.scale(1.3, 0.9, 1.7)?
    let d = s.box("D", 1.0, 1.0, 1.0)?.at(0.1, -0.3, 0.35)?.rot(-0.25, 0.15, 0.6)?.scale(0.6, 1.4, 1.1)?
    let e = s.box("E", 1.0, 1.0, 1.0)?.at(0.2, 0.2, 0.5)?.rot(0.1, -0.2, 0.4)?.scale(1.0, 1.0, 1.0)?
    let _ = sv.parent(p)?
    let _ = d.parent(sv)?
    let _ = e.parent(p)?
    let _ = sv.parent(q)?
    e.delete()?
    s.save_blend_current(out)?
}
"#;

const BUILD_RIG_BONE: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let seed = baku.arg_str("seed", "t06s04_rig.glb")
    let _ = s.import_glb(seed)?
    let rig = s.object("Rig")?
    s.armature_put(rig, [
        baku.BoneDef { name: "Root", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "Tip", parent: 0, head: [0.0, 1.0, 0.0], tail: [0.0, 2.0, 0.0], roll: 0.0 }
    ])?
    let prop = s.box("Prop", 0.2, 0.2, 0.2)?.at(0.5, 0.0, 0.25)?.rot(0.1, -0.2, 0.3)?.scale(1.5, 0.8, 1.2)?
    prop.parent_bone(rig, "Tip")?
    let _ = s.box("Target", 1.0, 1.0, 1.0)?.at(1.0, 2.0, 3.0)?.rot(0.4, 0.2, -0.6)?.scale(2.0, 0.5, 1.5)?
}
"#;

const BONE_PARENT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let oname = baku.arg_str("object", "Prop")
    let tname = baku.arg_str("target", "Rig")
    let bone = baku.arg_str("bone", "Root")
    let o = s.object(oname)?
    let t = s.object(tname)?
    o.parent_bone(t, bone)?
}
"#;

// ---------------------------------------------------------------------------
// Small assertions / parsers shared by the tests below.
// ---------------------------------------------------------------------------

fn trs_from_f32(raw: RawTrs) -> Trs {
    (
        [f64::from(raw.0.0), f64::from(raw.0.1), f64::from(raw.0.2)],
        [f64::from(raw.1.0), f64::from(raw.1.1), f64::from(raw.1.2)],
        [f64::from(raw.2.0), f64::from(raw.2.1), f64::from(raw.2.2)],
    )
}

fn push_trs_args(args: &mut Vec<(String, String)>, prefix: &str, trs: Trs) {
    for (i, value) in trs.0.iter().enumerate() {
        args.push(arg_f(&format!("{prefix}{i}"), *value));
    }
    for (i, value) in trs.1.iter().enumerate() {
        args.push(arg_f(&format!("{prefix}{}", 3 + i), *value));
    }
    for (i, value) in trs.2.iter().enumerate() {
        args.push(arg_f(&format!("{prefix}{}", 6 + i), *value));
    }
}

fn inspect_rows(sb: &Sandbox, session: &str, names: &[&str], prop: &str) -> Value {
    rpc_ok(
        sb,
        session,
        "scene.object_inspect",
        json!({ "objects": names, "frames": [1] }),
        prop,
    )
}

fn world_of(prop: &str, what: &str, row: &Value) -> DMat4 {
    json_mat4_row_major(prop, &format!("{what}.matrix_world"), &row["matrix_world"])
}

fn mat_translation(m: &DMat4) -> [f64; 3] {
    let w = m.w_axis;
    [w.x, w.y, w.z]
}

fn mat_max_diff(a: &DMat4, b: &DMat4) -> f64 {
    let ac = a.to_cols_array();
    let bc = b.to_cols_array();
    ac.iter()
        .zip(bc.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f64, f64::max)
}

fn linear_max_diff(a: &DMat4, b: &DMat4) -> f64 {
    let dx = (a.x_axis.truncate() - b.x_axis.truncate())
        .abs()
        .max_element();
    let dy = (a.y_axis.truncate() - b.y_axis.truncate())
        .abs()
        .max_element();
    let dz = (a.z_axis.truncate() - b.z_axis.truncate())
        .abs()
        .max_element();
    dx.max(dy).max(dz)
}

fn assert_local_parts(
    prop: &str,
    what: &str,
    row: &Value,
    want: Trs,
    loc_tol: f64,
    rs_tol: f64,
) {
    vec3_near(
        prop,
        &format!("{what}.local_location"),
        json_vec3(&row["local_location"]),
        want.0,
        loc_tol,
    );
    vec3_near(
        prop,
        &format!("{what}.local_rotation_euler"),
        json_vec3(&row["local_rotation_euler"]),
        want.1,
        rs_tol,
    );
    vec3_near(
        prop,
        &format!("{what}.local_scale"),
        json_vec3(&row["local_scale"]),
        want.2,
        rs_tol,
    );
}

fn assert_row_names(objects: &Value, expected: &[&str], prop: &str) {
    let names: Vec<&str> = objects
        .as_array()
        .map(|rows| rows.iter().filter_map(|r| r["name"].as_str()).collect())
        .unwrap_or_default();
    assert_eq!(names, expected, "{prop}: object_inspect row order");
}

fn parent_children_map(overview: &Value) -> BTreeMap<String, Vec<String>> {
    let mut out = BTreeMap::new();
    let Some(parents) = overview.get("parents").and_then(Value::as_array) else {
        return out;
    };
    for entry in parents {
        let Some(name) = entry["name"].as_str() else {
            continue;
        };
        let mut kids: Vec<String> = entry
            .get("children")
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        if !kids.is_empty() {
            kids.sort();
            out.insert(name.to_owned(), kids);
        }
    }
    out
}

fn children_map_from_pairs(pairs: &[(&str, &[&str])]) -> BTreeMap<String, Vec<String>> {
    pairs
        .iter()
        .map(|(parent, kids)| {
            let mut v: Vec<String> = kids.iter().map(|k| (*k).to_owned()).collect();
            v.sort();
            ((*parent).to_owned(), v)
        })
        .collect()
}

fn assert_overview_children(prop: &str, overview: &Value, expected: &[(&str, &[&str])]) {
    let got = parent_children_map(overview);
    let want = children_map_from_pairs(expected);
    assert_eq!(got, want, "{prop}: overview parent->children map");
}

fn detail_parents(sb: &Sandbox, session: &str, prop: &str) -> BTreeMap<String, Option<String>> {
    let detail = rpc_ok(sb, session, "scene.inspect", json!({ "detail": true }), prop);
    let mut out = BTreeMap::new();
    if let Some(rows) = detail["objects"].as_array() {
        for row in rows {
            if let Some(name) = row["name"].as_str() {
                let parent = row
                    .get("parent")
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                out.insert(name.to_owned(), parent);
            }
        }
    }
    out
}

fn parents_map(entries: &[(&str, Option<&str>)]) -> BTreeMap<String, Option<String>> {
    entries
        .iter()
        .map(|(name, parent)| ((*name).to_owned(), parent.map(str::to_owned)))
        .collect()
}

fn bone_groups(overview: &Value) -> BTreeMap<(String, String), Vec<String>> {
    let mut out = BTreeMap::new();
    let Some(parents) = overview.get("parents").and_then(Value::as_array) else {
        return out;
    };
    for entry in parents {
        let Some(parent) = entry["name"].as_str() else {
            continue;
        };
        let Some(bones) = entry.get("bones").and_then(Value::as_object) else {
            continue;
        };
        for (bone, arr) in bones {
            let mut kids: Vec<String> = arr
                .as_array()
                .map(|items| {
                    items
                        .iter()
                        .filter_map(|v| v.as_str().map(str::to_owned))
                        .collect()
                })
                .unwrap_or_default();
            if !kids.is_empty() {
                kids.sort();
                out.insert((parent.to_owned(), bone.to_owned()), kids);
            }
        }
    }
    out
}

fn bone_children_of(overview: &Value, object: &str) -> Vec<(String, String)> {
    bone_groups(overview)
        .into_iter()
        .filter(|(_, kids)| kids.iter().any(|k| k == object))
        .map(|(key, _)| key)
        .collect()
}

fn expect_script_error(out: &CmdOut, prop: &str) {
    assert_eq!(
        out.err_code().as_deref(),
        Some("SCRIPT_ERROR"),
        "{prop}: expected SCRIPT_ERROR\n{}",
        out.summary()
    );
}

fn sorted_names(sb: &Sandbox, session: &str, prop: &str) -> Vec<String> {
    let mut names = scene_names(sb, session, prop);
    names.sort();
    names
}

// ---------------------------------------------------------------------------
// P-BB-06D-S04-1: reparent / unparent subtree drop-world semantics (PBT)
// ---------------------------------------------------------------------------

#[test]
fn t06d_s04_01_reparent_unparent_subtree_drop_world_pbt() {
    const PROP: &str = "P-BB-06D-S04-1";
    let sb = Sandbox::new("t06-s04-1").expect("sandbox");
    let session = "s04a";
    let trs_generator = || {
        gens::tuple((
            gens::tuple((
                gens::f32_range(-2.0..=2.0),
                gens::f32_range(-2.0..=2.0),
                gens::f32_range(-2.0..=2.0),
            )),
            gens::tuple((
                gens::f32_range(-1.0..=1.0),
                gens::f32_range(-1.0..=1.0),
                gens::f32_range(-1.0..=1.0),
            )),
            gens::tuple((
                gens::f32_range(0.5..=2.0),
                gens::f32_range(0.5..=2.0),
                gens::f32_range(0.5..=2.0),
            )),
        ))
    };
    bb_property(
        PROP,
        6,
        gens::tuple((
            trs_generator(),
            trs_generator(),
            trs_generator(),
            trs_generator(),
        )),
        |_cx, val| {
            let (raw_p, raw_q, raw_s, raw_d) = val;
            let p = trs_from_f32(raw_p);
            let q = trs_from_f32(raw_q);
            let sv = trs_from_f32(raw_s);
            let d = trs_from_f32(raw_d);

            let mut args = Vec::new();
            push_trs_args(&mut args, "p", p);
            push_trs_args(&mut args, "q", q);
            push_trs_args(&mut args, "s", sv);
            push_trs_args(&mut args, "d", d);
            run_blood(&sb, session, BUILD_PQSD, true, &args, PROP);

            let lp = local_trs_dmat4(p.0, p.1, p.2);
            let lq = local_trs_dmat4(q.0, q.1, q.2);
            let ls = local_trs_dmat4(sv.0, sv.1, sv.2);
            let ld = local_trs_dmat4(d.0, d.1, d.2);
            let w_s_build = lp * ls;
            let w_d_build = w_s_build * ld;

            // Build: S under P, D under S.
            let res = inspect_rows(&sb, session, &["P", "Q", "S", "D"], PROP);
            let frame = frame_row(&res, 1);
            let objects = &frame["objects"];
            assert_row_names(objects, &["D", "P", "Q", "S"], PROP);
            let s_row = find_object(objects, "S");
            let d_row = find_object(objects, "D");
            assert_local_parts(PROP, "build S", s_row, sv, 5e-4, 5e-4);
            assert_local_parts(PROP, "build D", d_row, d, 5e-4, 5e-4);
            dmat4_near(
                PROP,
                "build world P",
                &world_of(PROP, "P", find_object(objects, "P")),
                &lp,
                3e-3,
            );
            dmat4_near(
                PROP,
                "build world Q",
                &world_of(PROP, "Q", find_object(objects, "Q")),
                &lq,
                3e-3,
            );
            dmat4_near(PROP, "build world S", &world_of(PROP, "S", s_row), &w_s_build, 3e-3);
            dmat4_near(PROP, "build world D", &world_of(PROP, "D", d_row), &w_d_build, 3e-3);
            let overview = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
            assert_overview_children(PROP, &overview, &[("P", &["S"]), ("S", &["D"])]);

            // S.parent(Q): drop-world under rotated/scaled Q.
            run_blood(
                &sb,
                session,
                REPARENT,
                false,
                &[arg_s("child", "S"), arg_s("parent", "Q")],
                PROP,
            );
            let w_s_q = lq * ls;
            let w_d_q = w_s_q * ld;
            let res = inspect_rows(&sb, session, &["P", "Q", "S", "D"], PROP);
            let frame = frame_row(&res, 1);
            let objects = &frame["objects"];
            assert_row_names(objects, &["D", "P", "Q", "S"], PROP);
            let s_row = find_object(objects, "S");
            let d_row = find_object(objects, "D");
            assert_local_parts(PROP, "reparented S", s_row, sv, 5e-4, 5e-4);
            assert_local_parts(PROP, "reparented D", d_row, d, 5e-4, 5e-4);
            let w_s_actual = world_of(PROP, "S", s_row);
            dmat4_near(PROP, "reparented world S", &w_s_actual, &w_s_q, 3e-3);
            dmat4_near(
                PROP,
                "reparented world D",
                &world_of(PROP, "D", d_row),
                &w_d_q,
                3e-3,
            );
            dmat4_near(
                PROP,
                "reparented world P",
                &world_of(PROP, "P", find_object(objects, "P")),
                &lp,
                3e-3,
            );
            dmat4_near(
                PROP,
                "reparented world Q",
                &world_of(PROP, "Q", find_object(objects, "Q")),
                &lq,
                3e-3,
            );
            if dist3(p.0, q.0) > 0.05 {
                let drop_diff = mat_max_diff(&w_s_build, &w_s_actual);
                prop_assert!(
                    drop_diff > 1e-2,
                    "{PROP}: reparent must drop world (diff {drop_diff}, P loc {:?}, Q loc {:?})",
                    p.0,
                    q.0
                );
            }
            let overview = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
            assert_overview_children(PROP, &overview, &[("Q", &["S"]), ("S", &["D"])]);

            // S.unparent(): S and D collapse to local-space worlds.
            run_blood(
                &sb,
                session,
                UNPARENT_OBJECT,
                false,
                &[arg_s("name", "S")],
                PROP,
            );
            let w_d_un = ls * ld;
            let res = inspect_rows(&sb, session, &["P", "Q", "S", "D"], PROP);
            let frame = frame_row(&res, 1);
            let objects = &frame["objects"];
            let s_row = find_object(objects, "S");
            let d_row = find_object(objects, "D");
            assert_local_parts(PROP, "unparented S", s_row, sv, 5e-4, 5e-4);
            assert_local_parts(PROP, "unparented D", d_row, d, 5e-4, 5e-4);
            dmat4_near(PROP, "unparented world S", &world_of(PROP, "S", s_row), &ls, 3e-3);
            dmat4_near(PROP, "unparented world D", &world_of(PROP, "D", d_row), &w_d_un, 3e-3);
            dmat4_near(
                PROP,
                "unparented world P",
                &world_of(PROP, "P", find_object(objects, "P")),
                &lp,
                3e-3,
            );
            dmat4_near(
                PROP,
                "unparented world Q",
                &world_of(PROP, "Q", find_object(objects, "Q")),
                &lq,
                3e-3,
            );
            let overview = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
            assert_overview_children(PROP, &overview, &[("S", &["D"])]);

            // D.parent(P): D moves under P, S stays a root, Q loses its only child.
            run_blood(
                &sb,
                session,
                REPARENT,
                false,
                &[arg_s("child", "D"), arg_s("parent", "P")],
                PROP,
            );
            let w_d_p = lp * ld;
            let res = inspect_rows(&sb, session, &["P", "Q", "S", "D"], PROP);
            let frame = frame_row(&res, 1);
            let objects = &frame["objects"];
            assert_row_names(objects, &["D", "P", "Q", "S"], PROP);
            let s_row = find_object(objects, "S");
            let d_row = find_object(objects, "D");
            assert_local_parts(PROP, "final S", s_row, sv, 5e-4, 5e-4);
            assert_local_parts(PROP, "final D", d_row, d, 5e-4, 5e-4);
            dmat4_near(PROP, "final world S", &world_of(PROP, "S", s_row), &ls, 3e-3);
            dmat4_near(PROP, "final world D", &world_of(PROP, "D", d_row), &w_d_p, 3e-3);
            dmat4_near(
                PROP,
                "final world P",
                &world_of(PROP, "P", find_object(objects, "P")),
                &lp,
                3e-3,
            );
            dmat4_near(
                PROP,
                "final world Q",
                &world_of(PROP, "Q", find_object(objects, "Q")),
                &lq,
                3e-3,
            );
            let overview = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
            assert_overview_children(PROP, &overview, &[("P", &["D"])]);
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-06D-S04-2: Obj.move_by world-space translation under moved parents (PBT)
// ---------------------------------------------------------------------------

#[test]
#[ignore = "known-bug: crates/ba-ffi/src/engine/object_ops.rs:192 — Obj.move_by adds the delta to local location instead of calling translate_world, so world-space moves under rotated/scaled parents are wrong"]
fn t06d_s04_02_move_by_world_space_under_reparented_parent_pbt() {
    const PROP: &str = "P-BB-06D-S04-2";
    let sb = Sandbox::new("t06-s04-2").expect("sandbox");
    let session = "s04b";
    let trs_generator = || {
        gens::tuple((
            gens::tuple((
                gens::f32_range(-2.0..=2.0),
                gens::f32_range(-2.0..=2.0),
                gens::f32_range(-2.0..=2.0),
            )),
            gens::tuple((
                gens::f32_range(-1.0..=1.0),
                gens::f32_range(-1.0..=1.0),
                gens::f32_range(-1.0..=1.0),
            )),
            gens::tuple((
                gens::f32_range(0.5..=2.0),
                gens::f32_range(0.5..=2.0),
                gens::f32_range(0.5..=2.0),
            )),
        ))
    };
    let delta_generator = || {
        gens::tuple((
            gens::f32_range(-1.5..=1.5),
            gens::f32_range(-1.5..=1.5),
            gens::f32_range(-1.5..=1.5),
        ))
    };
    bb_property(
        PROP,
        6,
        gens::tuple((
            trs_generator(),
            trs_generator(),
            trs_generator(),
            trs_generator(),
            delta_generator(),
            delta_generator(),
        )),
        |_cx, val| {
            let (raw_p, raw_q, raw_s, raw_d, raw_ds, raw_de) = val;
            let p = trs_from_f32(raw_p);
            let q = trs_from_f32(raw_q);
            let sv = trs_from_f32(raw_s);
            let d = trs_from_f32(raw_d);
            let delta_s = [
                f64::from(raw_ds.0),
                f64::from(raw_ds.1),
                f64::from(raw_ds.2),
            ];
            let delta_d = [
                f64::from(raw_de.0),
                f64::from(raw_de.1),
                f64::from(raw_de.2),
            ];

            let mut args = Vec::new();
            push_trs_args(&mut args, "p", p);
            push_trs_args(&mut args, "q", q);
            push_trs_args(&mut args, "s", sv);
            push_trs_args(&mut args, "d", d);
            args.push(arg_f("dx", delta_s[0]));
            args.push(arg_f("dy", delta_s[1]));
            args.push(arg_f("dz", delta_s[2]));
            args.push(arg_f("ex", delta_d[0]));
            args.push(arg_f("ey", delta_d[1]));
            args.push(arg_f("ez", delta_d[2]));
            run_blood(&sb, session, MOVE_PQSD, true, &args, PROP);

            let lp = local_trs_dmat4(p.0, p.1, p.2);
            let lq = local_trs_dmat4(q.0, q.1, q.2);
            let ls_pre = local_trs_dmat4(sv.0, sv.1, sv.2);
            let ld_pre = local_trs_dmat4(d.0, d.1, d.2);
            let w_s_pre = lq * ls_pre;
            let w_d_pre = w_s_pre * ld_pre;

            let local_delta_s = lq.inverse().transform_vector3(DVec3::from_array(delta_s));
            let s_post = (
                [
                    sv.0[0] + local_delta_s.x,
                    sv.0[1] + local_delta_s.y,
                    sv.0[2] + local_delta_s.z,
                ],
                sv.1,
                sv.2,
            );
            let ls_post = local_trs_dmat4(s_post.0, s_post.1, s_post.2);
            let w_s_post = lq * ls_post;
            let local_delta_d = w_s_post
                .inverse()
                .transform_vector3(DVec3::from_array(delta_d));
            let d_post = (
                [
                    d.0[0] + local_delta_d.x,
                    d.0[1] + local_delta_d.y,
                    d.0[2] + local_delta_d.z,
                ],
                d.1,
                d.2,
            );
            let ld_post = local_trs_dmat4(d_post.0, d_post.1, d_post.2);
            let w_d_post = w_s_post * ld_post;

            let res = inspect_rows(&sb, session, &["P", "Q", "S", "D"], PROP);
            let frame = frame_row(&res, 1);
            let objects = &frame["objects"];
            assert_row_names(objects, &["D", "P", "Q", "S"], PROP);
            let p_row = find_object(objects, "P");
            let q_row = find_object(objects, "Q");
            let s_row = find_object(objects, "S");
            let d_row = find_object(objects, "D");
            assert_local_parts(PROP, "P", p_row, p, 5e-4, 5e-4);
            assert_local_parts(PROP, "Q", q_row, q, 5e-4, 5e-4);
            assert_local_parts(PROP, "S", s_row, s_post, 3e-3, 5e-4);
            assert_local_parts(PROP, "D", d_row, d_post, 3e-3, 5e-4);
            dmat4_near(PROP, "world P", &world_of(PROP, "P", p_row), &lp, 3e-3);
            dmat4_near(PROP, "world Q", &world_of(PROP, "Q", q_row), &lq, 3e-3);
            let w_s_actual = world_of(PROP, "S", s_row);
            let w_d_actual = world_of(PROP, "D", d_row);
            dmat4_near(PROP, "world S after move_by", &w_s_actual, &w_s_post, 3e-3);
            dmat4_near(PROP, "world D after move_by", &w_d_actual, &w_d_post, 3e-3);

            let s_pre_t = mat_translation(&w_s_pre);
            let s_post_t = mat_translation(&w_s_actual);
            vec3_near(
                PROP,
                "S world translation delta",
                s_post_t,
                [
                    s_pre_t[0] + delta_s[0],
                    s_pre_t[1] + delta_s[1],
                    s_pre_t[2] + delta_s[2],
                ],
                2e-3,
            );
            let d_pre_t = mat_translation(&w_d_pre);
            let d_post_t = mat_translation(&w_d_actual);
            vec3_near(
                PROP,
                "D world translation delta",
                d_post_t,
                [
                    d_pre_t[0] + delta_s[0] + delta_d[0],
                    d_pre_t[1] + delta_s[1] + delta_d[1],
                    d_pre_t[2] + delta_s[2] + delta_d[2],
                ],
                2e-3,
            );
            let s_linear_diff = linear_max_diff(&w_s_actual, &w_s_pre);
            prop_assert!(
                s_linear_diff <= 2e-3,
                "{PROP}: move_by must preserve S rotation/scale (linear diff {s_linear_diff})"
            );
            let d_linear_diff = linear_max_diff(&w_d_actual, &w_d_pre);
            prop_assert!(
                d_linear_diff <= 2e-3,
                "{PROP}: move_by must preserve D rotation/scale (linear diff {d_linear_diff})"
            );
            let overview = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
            assert_overview_children(PROP, &overview, &[("Q", &["S"]), ("S", &["D"])]);
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-06D-S04-3: deleting root / mid / leaf parents keeps children alive
// ---------------------------------------------------------------------------

fn delete_object(sb: &Sandbox, session: &str, name: &str, prop: &str) {
    run_blood(
        sb,
        session,
        DELETE_OBJECT,
        false,
        &[arg_s("name", name)],
        prop,
    );
}

#[test]
fn t06d_s04_03_delete_root_mid_leaf_parent_survival_e2e() {
    const PROP: &str = "P-BB-06D-S04-3";
    let sb = Sandbox::new("t06-s04-3").expect("sandbox");
    let session = "s04c";
    let a_trs: Trs = ([0.5, -0.25, 0.75], [0.25, -0.35, 0.55], [1.5, 0.7, 2.0]);
    let b_trs: Trs = ([0.4, 0.2, -0.1], [0.1, 0.2, -0.4], [0.8, 1.2, 0.9]);
    let c_trs: Trs = ([-0.3, 0.6, 0.2], [-0.5, 0.1, 0.3], [1.1, 0.6, 1.4]);
    let d_trs: Trs = ([0.2, -0.4, 0.3], [0.4, -0.2, 0.6], [0.5, 1.5, 1.3]);
    let e_trs: Trs = ([0.1, 0.1, 0.4], [-0.3, 0.5, -0.1], [1.3, 0.9, 0.7]);
    let la = local_trs_dmat4(a_trs.0, a_trs.1, a_trs.2);
    let lb = local_trs_dmat4(b_trs.0, b_trs.1, b_trs.2);
    let lc = local_trs_dmat4(c_trs.0, c_trs.1, c_trs.2);
    let ld = local_trs_dmat4(d_trs.0, d_trs.1, d_trs.2);
    let le = local_trs_dmat4(e_trs.0, e_trs.1, e_trs.2);
    let old_w_d = la * lb * ld;
    let old_w_e = la * lc * le;

    run_blood(&sb, session, BUILD_ABCDE, true, &[], PROP);

    // Initial: A->{B,C}, B->D, C->E.
    let res = inspect_rows(&sb, session, &["A", "B", "C", "D", "E"], PROP);
    let frame = frame_row(&res, 1);
    let objects = &frame["objects"];
    assert_row_names(objects, &["A", "B", "C", "D", "E"], PROP);
    let w_b_init = la * lb;
    let w_c_init = la * lc;
    let w_d = lb * ld;
    let w_e = lc * le;
    dmat4_near(PROP, "initial A", &world_of(PROP, "A", find_object(objects, "A")), &la, 3e-3);
    dmat4_near(PROP, "initial B", &world_of(PROP, "B", find_object(objects, "B")), &w_b_init, 3e-3);
    dmat4_near(PROP, "initial C", &world_of(PROP, "C", find_object(objects, "C")), &w_c_init, 3e-3);
    dmat4_near(PROP, "initial D", &world_of(PROP, "D", find_object(objects, "D")), &old_w_d, 3e-3);
    dmat4_near(PROP, "initial E", &world_of(PROP, "E", find_object(objects, "E")), &old_w_e, 3e-3);
    let overview = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
    assert_overview_children(
        PROP,
        &overview,
        &[("A", &["B", "C"]), ("B", &["D"]), ("C", &["E"])],
    );
    assert_eq!(
        detail_parents(&sb, session, PROP),
        parents_map(&[
            ("A", None),
            ("B", Some("A")),
            ("C", Some("A")),
            ("D", Some("B")),
            ("E", Some("C")),
        ]),
        "{PROP}: initial detail parents"
    );

    // Delete root A: B, C become roots; D and E collapse to their new local worlds.
    delete_object(&sb, session, "A", PROP);
    assert_eq!(
        sorted_names(&sb, session, PROP),
        vec!["B".to_owned(), "C".to_owned(), "D".to_owned(), "E".to_owned()],
        "{PROP}: names after deleting A"
    );
    let res = inspect_rows(&sb, session, &["B", "C", "D", "E"], PROP);
    let frame = frame_row(&res, 1);
    let objects = &frame["objects"];
    assert_row_names(objects, &["B", "C", "D", "E"], PROP);
    assert_local_parts(PROP, "after del A B", find_object(objects, "B"), b_trs, 5e-4, 5e-4);
    assert_local_parts(PROP, "after del A C", find_object(objects, "C"), c_trs, 5e-4, 5e-4);
    assert_local_parts(PROP, "after del A D", find_object(objects, "D"), d_trs, 5e-4, 5e-4);
    assert_local_parts(PROP, "after del A E", find_object(objects, "E"), e_trs, 5e-4, 5e-4);
    let w_d_after_a = world_of(PROP, "D", find_object(objects, "D"));
    let w_e_after_a = world_of(PROP, "E", find_object(objects, "E"));
    dmat4_near(PROP, "after del A world B", &world_of(PROP, "B", find_object(objects, "B")), &lb, 3e-3);
    dmat4_near(PROP, "after del A world C", &world_of(PROP, "C", find_object(objects, "C")), &lc, 3e-3);
    dmat4_near(PROP, "after del A world D", &w_d_after_a, &w_d, 3e-3);
    dmat4_near(PROP, "after del A world E", &w_e_after_a, &w_e, 3e-3);
    assert!(
        mat_max_diff(&old_w_d, &w_d_after_a) > 1e-2,
        "{PROP}: deleting A must drop D's old parent world"
    );
    assert!(
        mat_max_diff(&old_w_e, &w_e_after_a) > 1e-2,
        "{PROP}: deleting A must drop E's old parent world"
    );
    let overview = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
    assert_overview_children(PROP, &overview, &[("B", &["D"]), ("C", &["E"])]);
    assert_eq!(
        detail_parents(&sb, session, PROP),
        parents_map(&[
            ("B", None),
            ("C", None),
            ("D", Some("B")),
            ("E", Some("C")),
        ]),
        "{PROP}: detail parents after deleting A"
    );
    let _ = rpc_err_code(
        &sb,
        session,
        "scene.object_inspect",
        json!({ "name": "A" }),
        "NOT_FOUND",
        PROP,
    );

    // Delete mid root B: D becomes a root and collapses to its local transform.
    delete_object(&sb, session, "B", PROP);
    assert_eq!(
        sorted_names(&sb, session, PROP),
        vec!["C".to_owned(), "D".to_owned(), "E".to_owned()],
        "{PROP}: names after deleting B"
    );
    let res = inspect_rows(&sb, session, &["C", "D", "E"], PROP);
    let frame = frame_row(&res, 1);
    let objects = &frame["objects"];
    assert_row_names(objects, &["C", "D", "E"], PROP);
    assert_local_parts(PROP, "after del B C", find_object(objects, "C"), c_trs, 5e-4, 5e-4);
    assert_local_parts(PROP, "after del B D", find_object(objects, "D"), d_trs, 5e-4, 5e-4);
    assert_local_parts(PROP, "after del B E", find_object(objects, "E"), e_trs, 5e-4, 5e-4);
    let w_c_before_e = world_of(PROP, "C", find_object(objects, "C"));
    let w_d_after_b = world_of(PROP, "D", find_object(objects, "D"));
    dmat4_near(PROP, "after del B world C", &w_c_before_e, &lc, 3e-3);
    dmat4_near(PROP, "after del B world D", &w_d_after_b, &ld, 3e-3);
    dmat4_near(PROP, "after del B world E", &world_of(PROP, "E", find_object(objects, "E")), &(lc * le), 3e-3);
    let overview = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
    assert_overview_children(PROP, &overview, &[("C", &["E"])]);
    assert_eq!(
        detail_parents(&sb, session, PROP),
        parents_map(&[("C", None), ("D", None), ("E", Some("C"))]),
        "{PROP}: detail parents after deleting B"
    );
    let _ = rpc_err_code(
        &sb,
        session,
        "scene.object_inspect",
        json!({ "name": "B" }),
        "NOT_FOUND",
        PROP,
    );

    // Delete leaf E: C stays a root with no children; C and D worlds unchanged.
    delete_object(&sb, session, "E", PROP);
    assert_eq!(
        sorted_names(&sb, session, PROP),
        vec!["C".to_owned(), "D".to_owned()],
        "{PROP}: names after deleting E"
    );
    let res = inspect_rows(&sb, session, &["C", "D"], PROP);
    let frame = frame_row(&res, 1);
    let objects = &frame["objects"];
    assert_row_names(objects, &["C", "D"], PROP);
    dmat4_near(PROP, "after del E world C", &world_of(PROP, "C", find_object(objects, "C")), &w_c_before_e, 2e-3);
    dmat4_near(PROP, "after del E world D", &world_of(PROP, "D", find_object(objects, "D")), &w_d_after_b, 2e-3);
    let overview = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
    assert_overview_children(PROP, &overview, &[]);
    assert_eq!(
        detail_parents(&sb, session, PROP),
        parents_map(&[("C", None), ("D", None)]),
        "{PROP}: detail parents after deleting E"
    );
    let _ = rpc_err_code(
        &sb,
        session,
        "scene.object_inspect",
        json!({ "name": "E" }),
        "NOT_FOUND",
        PROP,
    );

    // Delete root C: only D survives as an unparented root.
    delete_object(&sb, session, "C", PROP);
    assert_eq!(
        sorted_names(&sb, session, PROP),
        vec!["D".to_owned()],
        "{PROP}: names after deleting C"
    );
    let detail = inspect_object(&sb, session, "D", PROP);
    assert_eq!(detail["parent"], Value::Null, "{PROP}: D must be unparented");
    let d_world = json_mat4_row_major(PROP, "D.world_matrix", &detail["world_matrix"]);
    dmat4_near(PROP, "final D world", &d_world, &ld, 3e-3);
    let overview = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
    assert_overview_children(PROP, &overview, &[]);
    let _ = rpc_err_code(
        &sb,
        session,
        "scene.object_inspect",
        json!({ "name": "C" }),
        "NOT_FOUND",
        PROP,
    );
}

// ---------------------------------------------------------------------------
// P-BB-06D-S04-4: bone-parent -> plain-mesh reparent clears bone classification
// (isolated suspected-bug test; expected to fail until parent_type/parent_bone
// are cleared on object-parent writes)
// ---------------------------------------------------------------------------

#[test]
#[ignore = "known-bug: crates/ba-ffi/src/engine/object_ops.rs:249 — set_parent writes only the parent pointer and leaves partype=7/parsubstr, so a bone-parented object reparented to a plain mesh stays classified under the old bone instead of the object's children"]
fn t06d_s04_04_bone_parent_reparent_to_object_clears_type_e2e() {
    const PROP: &str = "P-BB-06D-S04-4";
    let sb = Sandbox::new("t06-s04-4").expect("sandbox");
    let session = "s04d";
    let seed = write_rig_seed_glb(&sb, "t06s04_rig.glb");
    let seed_s = seed.to_string_lossy().into_owned();
    run_blood(&sb, session, BUILD_RIG_BONE, true, &[arg_s("seed", &seed_s)], PROP);

    let overview = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
    assert_eq!(
        bone_children_of(&overview, "Prop"),
        vec![("Rig".to_owned(), "Tip".to_owned())],
        "{PROP}: Prop must start bone-parented under Rig/Tip"
    );
    let detail_before = inspect_object(&sb, session, "Prop", PROP);
    assert_eq!(detail_before["parent"], json!("Rig"), "{PROP}: initial parent");

    // Reparent the bone-parented Prop to a plain mesh with Obj.parent.
    run_blood(
        &sb,
        session,
        REPARENT,
        false,
        &[arg_s("child", "Prop"), arg_s("parent", "Target")],
        PROP,
    );

    let overview = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
    let children = parent_children_map(&overview);
    assert!(
        children
            .get("Target")
            .is_some_and(|kids| kids.iter().any(|k| k == "Prop")),
        "{PROP}: Prop must be classified under Target's object children, got {children:?}"
    );
    assert!(
        bone_children_of(&overview, "Prop").is_empty(),
        "{PROP}: stale bone classification after Obj.parent(Target): {:?}",
        bone_children_of(&overview, "Prop")
    );
    assert!(
        !bone_groups(&overview).contains_key(&("Target".to_owned(), "Tip".to_owned())),
        "{PROP}: Target must not expose a stale Tip bone grouping"
    );

    let detail = inspect_object(&sb, session, "Prop", PROP);
    assert_eq!(
        detail["parent"],
        json!("Target"),
        "{PROP}: parent after object reparent"
    );
    let prop_trs: Trs = ([0.5, 0.0, 0.25], [0.1, -0.2, 0.3], [1.5, 0.8, 1.2]);
    let target_trs: Trs = ([1.0, 2.0, 3.0], [0.4, 0.2, -0.6], [2.0, 0.5, 1.5]);
    vec3_near(
        PROP,
        "Prop local location",
        json_vec3(&detail["transform"]["location"]),
        prop_trs.0,
        5e-4,
    );
    vec3_near(
        PROP,
        "Prop local rotation",
        json_vec3(&detail["transform"]["rotation_euler"]),
        prop_trs.1,
        5e-4,
    );
    vec3_near(
        PROP,
        "Prop local scale",
        json_vec3(&detail["transform"]["scale"]),
        prop_trs.2,
        5e-4,
    );
    let want_world = local_trs_dmat4(target_trs.0, target_trs.1, target_trs.2)
        * local_trs_dmat4(prop_trs.0, prop_trs.1, prop_trs.2);
    let got_world = json_mat4_row_major(PROP, "Prop.world_matrix", &detail["world_matrix"]);
    dmat4_near(
        PROP,
        "Prop world after object reparent",
        &got_world,
        &want_world,
        2e-3,
    );
}

// ---------------------------------------------------------------------------
// P-BB-06D-S04-5: bone parenting unparent / reattach / validation errors
// ---------------------------------------------------------------------------

#[test]
fn t06d_s04_05_bone_parent_unparent_reattach_and_errors_e2e() {
    const PROP: &str = "P-BB-06D-S04-5";
    let sb = Sandbox::new("t06-s04-5").expect("sandbox");
    let session = "s04e";
    let seed = write_rig_seed_glb(&sb, "t06s04_rig.glb");
    let seed_s = seed.to_string_lossy().into_owned();
    run_blood(&sb, session, BUILD_RIG_BONE, true, &[arg_s("seed", &seed_s)], PROP);
    let prop_trs: Trs = ([0.5, 0.0, 0.25], [0.1, -0.2, 0.3], [1.5, 0.8, 1.2]);

    let overview = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
    assert_eq!(
        bone_children_of(&overview, "Prop"),
        vec![("Rig".to_owned(), "Tip".to_owned())],
        "{PROP}: initial bone parent grouping"
    );
    assert!(
        !parent_children_map(&overview)
            .values()
            .any(|kids| kids.iter().any(|k| k == "Prop")),
        "{PROP}: bone-parented Prop must not appear as an object child"
    );
    let detail = inspect_object(&sb, session, "Prop", PROP);
    assert_eq!(detail["parent"], json!("Rig"), "{PROP}: initial parent");

    // Unparent: Prop becomes a root at its local transform, no forest entry.
    run_blood(
        &sb,
        session,
        UNPARENT_OBJECT,
        false,
        &[arg_s("name", "Prop")],
        PROP,
    );
    let overview = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
    assert!(
        bone_children_of(&overview, "Prop").is_empty(),
        "{PROP}: unparented Prop must not be in any bones map"
    );
    assert!(
        !parent_children_map(&overview)
            .values()
            .any(|kids| kids.iter().any(|k| k == "Prop")),
        "{PROP}: unparented Prop must not be in any children list"
    );
    let detail = inspect_object(&sb, session, "Prop", PROP);
    assert_eq!(detail["parent"], Value::Null, "{PROP}: parent after unparent");
    let local = local_trs_dmat4(prop_trs.0, prop_trs.1, prop_trs.2);
    let got_world = json_mat4_row_major(PROP, "Prop.world_matrix", &detail["world_matrix"]);
    dmat4_near(PROP, "Prop world after unparent", &got_world, &local, 2e-3);

    // Reattach under a different bone of the same armature.
    run_blood(
        &sb,
        session,
        BONE_PARENT,
        false,
        &[
            arg_s("object", "Prop"),
            arg_s("target", "Rig"),
            arg_s("bone", "Root"),
        ],
        PROP,
    );
    let overview = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
    assert_eq!(
        bone_children_of(&overview, "Prop"),
        vec![("Rig".to_owned(), "Root".to_owned())],
        "{PROP}: reattached bone grouping"
    );
    let detail = inspect_object(&sb, session, "Prop", PROP);
    assert_eq!(detail["parent"], json!("Rig"), "{PROP}: parent after reattach");

    let before_detail = detail;
    let before_bones = bone_groups(&overview);
    let before_children = parent_children_map(&overview);

    // Missing bone must fail and leave the scene untouched.
    let bad_bone = run_blood_err(
        &sb,
        session,
        BONE_PARENT,
        false,
        &[
            arg_s("object", "Prop"),
            arg_s("target", "Rig"),
            arg_s("bone", "NoSuchBone"),
        ],
        PROP,
    );
    expect_script_error(&bad_bone, PROP);
    let after_bad_bone = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
    assert_eq!(
        bone_groups(&after_bad_bone),
        before_bones,
        "{PROP}: bad bone must not alter bone grouping"
    );
    assert_eq!(
        parent_children_map(&after_bad_bone),
        before_children,
        "{PROP}: bad bone must not alter children map"
    );
    assert_eq!(
        inspect_object(&sb, session, "Prop", PROP),
        before_detail,
        "{PROP}: bad bone must roll back Prop detail"
    );

    // Non-armature target must fail and leave the scene untouched.
    let bad_target = run_blood_err(
        &sb,
        session,
        BONE_PARENT,
        false,
        &[
            arg_s("object", "Prop"),
            arg_s("target", "Target"),
            arg_s("bone", "Root"),
        ],
        PROP,
    );
    expect_script_error(&bad_target, PROP);
    let after_bad_target = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
    assert_eq!(
        bone_groups(&after_bad_target),
        before_bones,
        "{PROP}: non-armature target must not alter bone grouping"
    );
    assert_eq!(
        parent_children_map(&after_bad_target),
        before_children,
        "{PROP}: non-armature target must not alter children map"
    );
    assert_eq!(
        inspect_object(&sb, session, "Prop", PROP),
        before_detail,
        "{PROP}: non-armature target must roll back Prop detail"
    );
}

// ---------------------------------------------------------------------------
// P-BB-06D-S04-6: save/reopen of reparented chains with identity parentinv
// ---------------------------------------------------------------------------

#[test]
fn t06d_s04_06_save_reopen_reparented_parent_inverse_e2e() {
    const PROP: &str = "P-BB-06D-S04-6";
    let sb = Sandbox::new("t06-s04-6").expect("sandbox");
    let session = "s04f";
    let reopened_session = "s04fr";
    let blend_rel = "t06s04_roundtrip.blend";
    let blend_abs = sb.path(blend_rel).to_string_lossy().into_owned();
    let p_trs: Trs = ([1.0, -0.5, 0.25], [0.3, -0.4, 0.7], [1.6, 0.6, 1.9]);
    let q_trs: Trs = ([-0.75, 0.4, 1.2], [-0.5, 0.25, 0.9], [0.7, 1.8, 0.55]);
    let s_trs: Trs = ([0.4, 0.8, -0.2], [0.2, 0.5, -0.3], [1.3, 0.9, 1.7]);
    let d_trs: Trs = ([0.1, -0.3, 0.35], [-0.25, 0.15, 0.6], [0.6, 1.4, 1.1]);

    let saved = run_blood(&sb, session, BUILD_SAVE, true, &[arg_s("out", blend_rel)], PROP);
    if let Some(warnings) = saved["warnings"].as_array() {
        assert!(
            warnings.is_empty(),
            "{PROP}: save warnings: {warnings:?}"
        );
    }
    let pre = inspect_rows(&sb, session, &["D", "P", "Q", "S"], PROP);
    let pre_frame = frame_row(&pre, 1);
    let pre_objects = &pre_frame["objects"];
    assert_row_names(pre_objects, &["D", "P", "Q", "S"], PROP);
    let pre_world_d = world_of(PROP, "D", find_object(pre_objects, "D"));
    let pre_world_p = world_of(PROP, "P", find_object(pre_objects, "P"));
    let pre_world_q = world_of(PROP, "Q", find_object(pre_objects, "Q"));
    let pre_world_s = world_of(PROP, "S", find_object(pre_objects, "S"));
    let pre_form = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
    assert_overview_children(PROP, &pre_form, &[("Q", &["S"]), ("S", &["D"])]);
    let pre_detail = detail_parents(&sb, session, PROP);
    assert_eq!(
        pre_detail,
        parents_map(&[
            ("D", Some("S")),
            ("P", None),
            ("Q", None),
            ("S", Some("Q")),
        ]),
        "{PROP}: pre-save detail parents"
    );

    let opened = rpc_ok(
        &sb,
        reopened_session,
        "session.open",
        json!({ "path": blend_abs }),
        PROP,
    );
    assert_eq!(
        opened["object_count"].as_u64(),
        Some(4),
        "{PROP}: reopened object_count: {opened}"
    );
    if let Some(warnings) = opened.get("warnings").and_then(Value::as_array) {
        assert!(
            warnings.is_empty(),
            "{PROP}: open warnings: {warnings:?}"
        );
    }
    let names = sorted_names(&sb, reopened_session, PROP);
    assert_eq!(
        names,
        vec![
            "D".to_owned(),
            "P".to_owned(),
            "Q".to_owned(),
            "S".to_owned()
        ],
        "{PROP}: reopened names"
    );
    let _ = rpc_err_code(
        &sb,
        reopened_session,
        "scene.object_inspect",
        json!({ "name": "E" }),
        "NOT_FOUND",
        PROP,
    );

    let re = inspect_rows(&sb, reopened_session, &["D", "P", "Q", "S"], PROP);
    let re_frame = frame_row(&re, 1);
    let re_objects = &re_frame["objects"];
    assert_row_names(re_objects, &["D", "P", "Q", "S"], PROP);
    let re_form = rpc_ok(&sb, reopened_session, "scene.inspect", json!({}), PROP);
    assert_overview_children(PROP, &re_form, &[("Q", &["S"]), ("S", &["D"])]);
    assert_eq!(
        detail_parents(&sb, reopened_session, PROP),
        pre_detail,
        "{PROP}: reopened detail parents differ from pre-save"
    );
    assert_local_parts(PROP, "reopened P", find_object(re_objects, "P"), p_trs, 5e-4, 5e-4);
    assert_local_parts(PROP, "reopened Q", find_object(re_objects, "Q"), q_trs, 5e-4, 5e-4);
    assert_local_parts(PROP, "reopened S", find_object(re_objects, "S"), s_trs, 5e-4, 5e-4);
    assert_local_parts(PROP, "reopened D", find_object(re_objects, "D"), d_trs, 5e-4, 5e-4);
    let lq = local_trs_dmat4(q_trs.0, q_trs.1, q_trs.2);
    let ls = local_trs_dmat4(s_trs.0, s_trs.1, s_trs.2);
    let ld = local_trs_dmat4(d_trs.0, d_trs.1, d_trs.2);
    let w_s_oracle = lq * ls;
    let w_d_oracle = w_s_oracle * ld;
    let re_world_s = world_of(PROP, "S", find_object(re_objects, "S"));
    let re_world_d = world_of(PROP, "D", find_object(re_objects, "D"));
    dmat4_near(PROP, "reopened S world oracle", &re_world_s, &w_s_oracle, 3e-3);
    dmat4_near(PROP, "reopened D world oracle", &re_world_d, &w_d_oracle, 3e-3);
    dmat4_near(PROP, "reopened S world == pre-save", &re_world_s, &pre_world_s, 2e-3);
    dmat4_near(PROP, "reopened D world == pre-save", &re_world_d, &pre_world_d, 2e-3);
    dmat4_near(
        PROP,
        "reopened P world == pre-save",
        &world_of(PROP, "P", find_object(re_objects, "P")),
        &pre_world_p,
        2e-3,
    );
    dmat4_near(
        PROP,
        "reopened Q world == pre-save",
        &world_of(PROP, "Q", find_object(re_objects, "Q")),
        &pre_world_q,
        2e-3,
    );

}

// ---------------------------------------------------------------------------
// P-BB-06D-S04-6b: world-space move_by on a reopened reparented chain
// ---------------------------------------------------------------------------

#[test]
#[ignore = "known-bug: crates/ba-ffi/src/engine/object_ops.rs:192 — Obj.move_by adds the delta to local location instead of calling translate_world, so world-space moves under rotated/scaled parents are wrong"]
fn t06d_s04_06b_save_reopen_move_by_world_space_e2e() {
    const PROP: &str = "P-BB-06D-S04-6b";
    let sb = Sandbox::new("t06-s04-6b").expect("sandbox");
    let session = "s04fm";
    let reopened_session = "s04fmr";
    let blend_rel = "t06s04_moveby_roundtrip.blend";
    let blend_abs = sb.path(blend_rel).to_string_lossy().into_owned();
    let q_trs: Trs = ([-0.75, 0.4, 1.2], [-0.5, 0.25, 0.9], [0.7, 1.8, 0.55]);
    let s_trs: Trs = ([0.4, 0.8, -0.2], [0.2, 0.5, -0.3], [1.3, 0.9, 1.7]);
    let d_trs: Trs = ([0.1, -0.3, 0.35], [-0.25, 0.15, 0.6], [0.6, 1.4, 1.1]);

    run_blood(&sb, session, BUILD_SAVE, true, &[arg_s("out", blend_rel)], PROP);
    let pre = inspect_rows(&sb, session, &["D", "P", "Q", "S"], PROP);
    let pre_frame = frame_row(&pre, 1);
    let pre_objects = &pre_frame["objects"];
    assert_row_names(pre_objects, &["D", "P", "Q", "S"], PROP);
    let pre_world_s = world_of(PROP, "S", find_object(pre_objects, "S"));
    let pre_world_d = world_of(PROP, "D", find_object(pre_objects, "D"));

    let opened = rpc_ok(
        &sb,
        reopened_session,
        "session.open",
        json!({ "path": blend_abs }),
        PROP,
    );
    assert_eq!(
        opened["object_count"].as_u64(),
        Some(4),
        "{PROP}: reopened object_count: {opened}"
    );
    let re = inspect_rows(&sb, reopened_session, &["D", "P", "Q", "S"], PROP);
    let re_frame = frame_row(&re, 1);
    assert_row_names(&re_frame["objects"], &["D", "P", "Q", "S"], PROP);

    // World-space move_by on the reopened chain: identity parentinv composition.
    let delta = [0.75, -1.25, 0.5];
    run_blood(
        &sb,
        reopened_session,
        MOVE_BY,
        false,
        &[
            arg_s("name", "S"),
            arg_f("dx", delta[0]),
            arg_f("dy", delta[1]),
            arg_f("dz", delta[2]),
        ],
        PROP,
    );
    let moved = inspect_rows(&sb, reopened_session, &["D", "P", "Q", "S"], PROP);
    let moved_frame = frame_row(&moved, 1);
    let moved_objects = &moved_frame["objects"];
    assert_row_names(moved_objects, &["D", "P", "Q", "S"], PROP);
    let s_row = find_object(moved_objects, "S");
    let d_row = find_object(moved_objects, "D");
    let world_s_moved = world_of(PROP, "S", s_row);
    let world_d_moved = world_of(PROP, "D", d_row);
    let s_pre_t = mat_translation(&pre_world_s);
    vec3_near(
        PROP,
        "S world translation delta",
        mat_translation(&world_s_moved),
        [
            s_pre_t[0] + delta[0],
            s_pre_t[1] + delta[1],
            s_pre_t[2] + delta[2],
        ],
        2e-3,
    );
    let d_pre_t = mat_translation(&pre_world_d);
    vec3_near(
        PROP,
        "D world translation delta",
        mat_translation(&world_d_moved),
        [
            d_pre_t[0] + delta[0],
            d_pre_t[1] + delta[1],
            d_pre_t[2] + delta[2],
        ],
        2e-3,
    );
    let s_linear_diff = linear_max_diff(&world_s_moved, &pre_world_s);
    assert!(
        s_linear_diff <= 2e-3,
        "{PROP}: S linear block changed by move_by (diff {s_linear_diff})"
    );
    let d_linear_diff = linear_max_diff(&world_d_moved, &pre_world_d);
    assert!(
        d_linear_diff <= 2e-3,
        "{PROP}: D linear block changed by move_by (diff {d_linear_diff})"
    );
    let lq = local_trs_dmat4(q_trs.0, q_trs.1, q_trs.2);
    let ld = local_trs_dmat4(d_trs.0, d_trs.1, d_trs.2);
    let local_delta_s = lq.inverse().transform_vector3(DVec3::from_array(delta));
    let s_want: Trs = (
        [
            s_trs.0[0] + local_delta_s.x,
            s_trs.0[1] + local_delta_s.y,
            s_trs.0[2] + local_delta_s.z,
        ],
        s_trs.1,
        s_trs.2,
    );
    assert_local_parts(PROP, "S after reopened move_by", s_row, s_want, 3e-3, 5e-4);
    assert_local_parts(PROP, "D after reopened move_by", d_row, d_trs, 5e-4, 5e-4);
    let ls_post = local_trs_dmat4(s_want.0, s_want.1, s_want.2);
    let w_s_post = lq * ls_post;
    let w_d_post = w_s_post * ld;
    dmat4_near(PROP, "S world after reopened move_by", &world_s_moved, &w_s_post, 3e-3);
    dmat4_near(PROP, "D world after reopened move_by", &world_d_moved, &w_d_post, 3e-3);
    let moved_form = rpc_ok(&sb, reopened_session, "scene.inspect", json!({}), PROP);
    assert_overview_children(PROP, &moved_form, &[("Q", &["S"]), ("S", &["D"])]);
}
