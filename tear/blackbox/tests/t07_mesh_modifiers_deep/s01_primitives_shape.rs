//! T07 deep, track T07-09: Blood primitives, procedural builders, topology,
//! signed volume, atomic rejection, read/update mesh, and world winding.

use ba_tear_bb::bb_property;
use crate::common::{
    arg_b, arg_f, arg_s, arg_u, assert_closed_inspect, blood_stdout, inspect_mesh, json_num,
    json_vec3, near, near_rel, rpc_err, rpc_ok, run_blood, run_blood_err, scene_names,
};
use ba_tear_bb::Sandbox;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::f64::consts::{PI, TAU};
use tear_pbt::prelude::*;

fn round4(x: f64) -> f64 {
    (x * 10000.0).round() / 10000.0
}

fn count(v: &Value, key: &str) -> i64 {
    v[key]
        .as_i64()
        .unwrap_or_else(|| panic!("expected integer field {key} in {v}"))
}

fn assert_closed_genus(prop: &str, what: &str, v: &Value, want_genus: i64) {
    assert_closed_inspect(prop, what, v);
    assert_eq!(
        count(v, "connected_components"),
        1,
        "{prop} {what}: connected components"
    );
    assert_eq!(count(v, "genus"), want_genus, "{prop} {what}: genus");
}

fn assert_closed_shape(
    prop: &str,
    what: &str,
    v: &Value,
    want_verts: i64,
    want_tris: i64,
    want_genus: i64,
) {
    assert_closed_genus(prop, what, v, want_genus);
    let verts = count(v, "vertices");
    let tris = count(v, "triangles");
    assert_eq!(verts, want_verts, "{prop} {what}: vertices");
    assert_eq!(tris, want_tris, "{prop} {what}: triangles");
    assert_eq!(
        tris % 2,
        0,
        "{prop} {what}: closed triangulated face count is even"
    );
    let euler = verts - tris / 2;
    let want_euler = 2 - 2 * want_genus;
    assert_eq!(
        euler, want_euler,
        "{prop} {what}: Euler characteristic V-E+F (E=3F/2)"
    );
}

fn assert_inside_radius(prop: &str, what: &str, bbox_min: [f64; 3], bbox_max: [f64; 3], r: f64, n: u32) {
    let bound = r + 1e-3;
    let min_extent = 2.0 * r * (PI / f64::from(n)).cos() - 2e-3;
    for axis in 0..2 {
        assert!(
            bbox_min[axis] >= -bound && bbox_max[axis] <= bound,
            "{prop} {what}: axis {axis} bbox [{}, {}] exceeds inscribed radius {r}",
            bbox_min[axis],
            bbox_max[axis]
        );
        let extent = bbox_max[axis] - bbox_min[axis];
        assert!(
            extent >= min_extent,
            "{prop} {what}: axis {axis} extent {extent} below polygon bound {min_extent}"
        );
    }
}

fn out_f64(stdout: &str, key: &str) -> f64 {
    for line in stdout.lines() {
        let mut parts = line.split_whitespace();
        if parts.next() == Some(key) {
            return parts
                .next()
                .unwrap_or_else(|| panic!("{key} missing value in {line:?}"))
                .parse()
                .unwrap_or_else(|_| panic!("{key} not numeric in {line:?}"));
        }
    }
    panic!("no line starting with {key} in stdout:\n{stdout}");
}

fn out_near(stdout: &str, key: &str, want: f64, tol: f64) -> f64 {
    let got = out_f64(stdout, key);
    assert!(
        (got - want).abs() <= tol,
        "{key}: got {got}, want {want}, tol {tol}"
    );
    got
}

const PRIM_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let bx = baku.arg_f32("bx", 1.0)
    let by = baku.arg_f32("by", 1.0)
    let bz = baku.arg_f32("bz", 1.0)
    let r = baku.arg_f32("r", 0.5)
    let h = baku.arg_f32("h", 1.0)
    let inner = baku.arg_f32("inner", 0.25)
    let segs = baku.arg_u32("segs", 16u32)
    let _ = s.box("B", bx, by, bz)?
    let _ = s.cylinder("C", r, h, segs)?
    let _ = s.cone("K", r, h, segs)?
    let _ = s.tube("T", r, inner, h, segs)?
    let _ = s.sphere("S", r, segs)?
}
"#;

/// P-BB-07D-S01-1: exact primitive topology counts, Euler characteristic, and
/// polygonal analytic signed volume across dimensions and segment counts.
#[test]
fn t07d_s01_primitive_exact_topology_and_polygonal_volume() {
    const PROP: &str = "P-BB-07D-S01-1";
    let sb = Sandbox::new("t07-s01-1").unwrap();
    bb_property(
        PROP,
        8,
        gens::tuple((
            gens::f32_range(0.4..=2.0),
            gens::f32_range(0.4..=2.0),
            gens::f32_range(0.4..=2.0),
            gens::f32_range(0.2..=1.2),
            gens::f32_range(0.3..=2.0),
            gens::f32_range(0.15..=0.7),
            gens::u32_range(13..=40),
        )),
        |_cx, val| {
            let (bx, by, bz, r, h, frac, segs) = val;
            let bx = round4(f64::from(bx));
            let by = round4(f64::from(by));
            let bz = round4(f64::from(bz));
            let r = round4(f64::from(r));
            let h = round4(f64::from(h));
            let inner = round4(r * f64::from(frac));
            assert!(inner > 0.0 && inner < r, "{PROP}: generated inner {inner} vs r {r}");
            let args = [
                arg_f("bx", bx),
                arg_f("by", by),
                arg_f("bz", bz),
                arg_f("r", r),
                arg_f("h", h),
                arg_f("inner", inner),
                arg_u("segs", segs),
            ];
            run_blood(&sb, "s", PRIM_SCRIPT, true, &args, PROP);

            let n = segs;
            let nf = f64::from(n);
            let area_n = 0.5 * nf * (TAU / nf).sin() * r * r;

            let box_v = inspect_mesh(&sb, "s", "B", PROP);
            assert_closed_shape(PROP, "box", &box_v, 8, 12, 0);
            near_rel(PROP, "box volume", json_num(&box_v["signed_volume"]), bx * by * bz, 1e-4, 1e-6);
            let bmin = json_vec3(&box_v["bbox"]["min"]);
            let bmax = json_vec3(&box_v["bbox"]["max"]);
            for axis in 0..3 {
                let half = [bx, by, bz][axis] * 0.5;
                near(PROP, "box bbox min", bmin[axis], -half, 1e-4);
                near(PROP, "box bbox max", bmax[axis], half, 1e-4);
            }

            let cyl_v = inspect_mesh(&sb, "s", "C", PROP);
            assert_closed_shape(PROP, "cylinder", &cyl_v, 2 * i64::from(n), 4 * i64::from(n) - 4, 0);
            near_rel(PROP, "cylinder volume", json_num(&cyl_v["signed_volume"]), area_n * h, 1e-4, 1e-6);
            let cmin = json_vec3(&cyl_v["bbox"]["min"]);
            let cmax = json_vec3(&cyl_v["bbox"]["max"]);
            assert_inside_radius(PROP, "cylinder", cmin, cmax, r, n);
            near(PROP, "cylinder z min", cmin[2], -h * 0.5, 1e-4);
            near(PROP, "cylinder z max", cmax[2], h * 0.5, 1e-4);

            let cone_v = inspect_mesh(&sb, "s", "K", PROP);
            assert_closed_shape(PROP, "cone", &cone_v, i64::from(n) + 1, 2 * i64::from(n) - 2, 0);
            near_rel(PROP, "cone volume", json_num(&cone_v["signed_volume"]), area_n * h / 3.0, 1e-4, 1e-6);
            let kmin = json_vec3(&cone_v["bbox"]["min"]);
            let kmax = json_vec3(&cone_v["bbox"]["max"]);
            assert_inside_radius(PROP, "cone", kmin, kmax, r, n);
            near(PROP, "cone z min", kmin[2], -h * 0.5, 1e-4);
            near(PROP, "cone z max", kmax[2], h * 0.5, 1e-4);

            let tube_v = inspect_mesh(&sb, "s", "T", PROP);
            assert_closed_shape(PROP, "tube", &tube_v, 4 * i64::from(n), 8 * i64::from(n), 1);
            let annular = area_n * (1.0 - (inner / r) * (inner / r)) * h;
            near_rel(PROP, "tube volume", json_num(&tube_v["signed_volume"]), annular, 1e-4, 1e-6);
            let tmin = json_vec3(&tube_v["bbox"]["min"]);
            let tmax = json_vec3(&tube_v["bbox"]["max"]);
            assert_inside_radius(PROP, "tube", tmin, tmax, r, n);
            near(PROP, "tube z min", tmin[2], -h * 0.5, 1e-4);
            near(PROP, "tube z max", tmax[2], h * 0.5, 1e-4);

            let k = n.div_ceil(4);
            let sphere_v = inspect_mesh(&sb, "s", "S", PROP);
            assert_closed_shape(
                PROP,
                "sphere",
                &sphere_v,
                i64::from(4 * k * k + 2),
                i64::from(8 * k * k),
                0,
            );
            let sphere_vol = json_num(&sphere_v["signed_volume"]);
            let analytic = (4.0 / 3.0) * PI * r * r * r;
            assert!(
                sphere_vol <= analytic * (1.0 + 1e-4),
                "{PROP}: inscribed sphere volume {sphere_vol} exceeds analytic {analytic}"
            );
            let rel_err = (analytic - sphere_vol) / analytic;
            // The octahedral sphere's inscribed polygonal error scales as ~1.4 / k^2.
            let limit = 1.5 / (f64::from(k) * f64::from(k));
            assert!(
                rel_err <= limit,
                "{PROP}: sphere k={k} volume error {rel_err} exceeds {limit}"
            );
            let smin = json_vec3(&sphere_v["bbox"]["min"]);
            let smax = json_vec3(&sphere_v["bbox"]["max"]);
            let stol = 1e-3 * r + 1e-4;
            for axis in 0..3 {
                near(PROP, "sphere bbox min", smin[axis], -r, stol);
                near(PROP, "sphere bbox max", smax[axis], r, stol);
            }
        },
    )
    .check();
}

const BAD_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let op = baku.arg_str("op", "box")
    let a = baku.arg_f32("a", 1.0)
    let b = baku.arg_f32("b", 1.0)
    let c = baku.arg_f32("c", 1.0)
    let n = baku.arg_u32("segs", 16u32)
    if op == "box" {
        let _ = s.box("Bad", a, b, c)?
    } else if op == "plane" {
        let _ = s.plane("Bad", a, b)?
    } else if op == "sphere" {
        let _ = s.sphere("Bad", a, n)?
    } else if op == "cyl" {
        let _ = s.cylinder("Bad", a, b, n)?
    } else if op == "cone" {
        let _ = s.cone("Bad", a, b, n)?
    } else if op == "tube" {
        let _ = s.tube("Bad", a, b, c, n)?
    } else if op == "mesh_empty" {
        let _ = s.mesh("Bad", [0.0, 0.0, 0.0], [0u32, 1u32, 2u32])?
    } else if op == "mesh_rep" {
        let _ = s.mesh("Bad", [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0u32, 0u32, 1u32])?
    } else if op == "mesh_oob" {
        let _ = s.mesh("Bad", [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0u32, 1u32, 3u32])?
    } else if op == "lathe_segs" {
        let _ = s.lathe("Bad", [0.1, 0.0, 0.2, 1.0], n, false)?
    } else if op == "lathe_neg" {
        let _ = s.lathe("Bad", [-0.1, 0.0, 0.2, 1.0], 16u32, false)?
    } else if op == "lathe_inner_axis" {
        let _ = s.lathe("Bad", [0.0, 0.0, 0.0, 1.0, 0.2, 2.0], 16u32, false)?
    } else if op == "sweep_pt" {
        let _ = s.sweep("Bad", [-0.1, -0.1, 0.1, -0.1, 0.1, 0.1, -0.1, 0.1], [0.0, 0.0, 0.0])?
    } else if op == "sweep_back" {
        let _ = s.sweep("Bad", [-0.1, -0.1, 0.1, -0.1, 0.1, 0.1, -0.1, 0.1], [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])?
    } else if op == "sweep_bad_prof" {
        let _ = s.sweep("Bad", [0.1], [0.0, 0.0, 0.0, 0.0, 0.0, 1.0])?
    } else if op == "rbox_r0" {
        let _ = s.rounded_box("Bad", a, b, c, 0.0, n)?
    } else if op == "rbox_segs0" {
        let _ = s.rounded_box("Bad", a, b, c, 0.1, 0u32)?
    } else if op == "rbox_big" {
        let _ = s.rounded_box("Bad", a, b, c, 0.6, n)?
    } else if op == "update_short" {
        let o = s.object("Sentinel")?
        let _ = o.update_mesh([0.0, 0.0, 0.0], [], [])?
    } else if op == "update_norm" {
        let o = s.object("Sentinel")?
        let _ = o.update_mesh([0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0u32, 1u32, 2u32, 0u32, 2u32, 1u32])?
    } else {
        let _ = s.rounded_box("Bad", a, b, c, 0.6, n)?
    }
}
"#;

const SENTINEL_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("Sentinel", 1.0, 1.0, 1.0)?
}
"#;

/// P-BB-07D-S01-2: every invalid primitive/procedural constructor argument is
/// rejected atomically without panics, legacy codes, stray objects, or damage
/// to an existing sentinel object.
#[test]
fn t07d_s01_primitive_and_procedural_rejections_atomic() {
    const PROP: &str = "P-BB-07D-S01-2";
    let sb = Sandbox::new("t07-s01-2").unwrap();
    run_blood(&sb, "s", SENTINEL_SCRIPT, true, &[], PROP);

    let cases: &[(&str, f64, f64, f64, u32)] = &[
        ("box", 0.0, 1.0, 1.0, 16),
        ("box", 1.0, -1.0, 1.0, 16),
        ("plane", 0.0, 1.0, 0.0, 16),
        ("sphere", 0.0, 0.0, 0.0, 16),
        ("sphere", 0.5, 0.0, 0.0, 2),
        ("cyl", 0.0, 1.0, 0.0, 16),
        ("cyl", 0.5, 0.0, 0.0, 16),
        ("cyl", 0.5, 1.0, 0.0, 2),
        ("cone", 0.0, 1.0, 0.0, 16),
        ("cone", 0.5, 0.0, 0.0, 16),
        ("cone", 0.5, 1.0, 0.0, 2),
        ("tube", 0.5, 0.0, 1.0, 16),
        ("tube", 0.5, 0.5, 1.0, 16),
        ("tube", 0.5, 0.8, 1.0, 16),
        ("mesh_empty", 0.0, 0.0, 0.0, 16),
        ("mesh_rep", 0.0, 0.0, 0.0, 16),
        ("mesh_oob", 0.0, 0.0, 0.0, 16),
        ("lathe_segs", 0.0, 0.0, 0.0, 2),
        ("lathe_neg", 0.0, 0.0, 0.0, 16),
        ("lathe_inner_axis", 0.0, 0.0, 0.0, 16),
        ("sweep_pt", 0.0, 0.0, 0.0, 16),
        ("sweep_back", 0.0, 0.0, 0.0, 16),
        ("sweep_bad_prof", 0.0, 0.0, 0.0, 16),
        ("rbox_r0", 1.0, 1.0, 1.0, 16),
        ("rbox_segs0", 1.0, 1.0, 1.0, 0),
        ("rbox_big", 1.0, 1.0, 1.0, 16),
        ("update_short", 0.0, 0.0, 0.0, 16),
        ("update_norm", 0.0, 0.0, 0.0, 16),
    ];

    for (idx, &(op, a, b, c, segs)) in cases.iter().enumerate() {
        let args = [
            arg_s("op", op),
            arg_f("a", a),
            arg_f("b", b),
            arg_f("c", c),
            arg_u("segs", segs),
        ];
        let out = run_blood_err(&sb, "s", BAD_SCRIPT, false, &args, PROP);
        assert!(
            !out.summary().trim().is_empty(),
            "{PROP}: case {idx} {op} produced empty error output"
        );
        let names = scene_names(&sb, "s", PROP);
        assert_eq!(
            names,
            vec!["Sentinel".to_owned()],
            "{PROP}: case {idx} {op} mutated scene objects"
        );
    }

    let sentinel = inspect_mesh(&sb, "s", "Sentinel", PROP);
    assert_closed_shape(PROP, "sentinel", &sentinel, 8, 12, 0);
    near_rel(PROP, "sentinel volume", json_num(&sentinel["signed_volume"]), 1.0, 1e-4, 1e-6);
    rpc_err(
        &sb,
        "s",
        "scene.object_inspect",
        json!({"name": "Bad"}),
        PROP,
    );
}

const LATHE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let r0 = baku.arg_f32("r0", 0.1)
    let r1 = baku.arg_f32("r1", 0.4)
    let h = baku.arg_f32("h", 1.0)
    let segs = baku.arg_u32("segs", 24u32)
    let closed = baku.arg_bool("closed", true)
    let rev = baku.arg_bool("rev", false)
    if closed {
        if rev {
            let _ = s.lathe("L", [r0, h, r1, h, r1, 0.0, r0, 0.0], segs, true)?
        } else {
            let _ = s.lathe("L", [r0, 0.0, r1, 0.0, r1, h, r0, h], segs, true)?
        }
    } else {
        if rev {
            let _ = s.lathe("L", [r1, h, r0, 0.0], segs, false)?
        } else {
            let _ = s.lathe("L", [r0, 0.0, r1, h], segs, false)?
        }
    }
}
"#;

/// P-BB-07D-S01-3: open capped lathe solids and closed hollow lathe rings obey
/// exact polygonal volume, topology, orientation, and reversal invariants.
#[test]
fn t07d_s01_lathe_open_closed_revolved_volume() {
    const PROP: &str = "P-BB-07D-S01-3";
    let sb = Sandbox::new("t07-s01-3").unwrap();
    bb_property(
        PROP,
        8,
        gens::tuple((
            gens::f32_range(0.05..=0.4),
            gens::f32_range(0.05..=0.35),
            gens::f32_range(0.1..=1.5),
            gens::u32_range(6..=48),
            gens::bool(),
            gens::bool(),
        )),
        |_cx, val| {
            let (r0, dr, h, segs, closed, rev) = val;
            let r0 = round4(f64::from(r0));
            let r1 = round4(r0 + f64::from(dr));
            let h = round4(f64::from(h));
            assert!(r1 > r0, "{PROP}: generated r1 {r1} <= r0 {r0}");
            let args = [
                arg_f("r0", r0),
                arg_f("r1", r1),
                arg_f("h", h),
                arg_u("segs", segs),
                arg_b("closed", closed),
                arg_b("rev", rev),
            ];
            run_blood(&sb, "s", LATHE_SCRIPT, true, &args, PROP);
            let v = inspect_mesh(&sb, "s", "L", PROP);
            let n = segs;
            let nf = f64::from(n);
            let bmin = json_vec3(&v["bbox"]["min"]);
            let bmax = json_vec3(&v["bbox"]["max"]);
            if closed {
                assert_closed_shape(PROP, "closed lathe", &v, 4 * i64::from(n), 8 * i64::from(n), 1);
                let want = 0.5 * nf * (TAU / nf).sin() * (r1 * r1 - r0 * r0) * h;
                near_rel(PROP, "closed lathe volume", json_num(&v["signed_volume"]), want, 1e-4, 1e-6);
            } else {
                assert_closed_shape(PROP, "open lathe", &v, 2 * i64::from(n) + 2, 4 * i64::from(n), 0);
                let want = (1.0 / 6.0) * nf * (TAU / nf).sin() * h * (r0 * r0 + r0 * r1 + r1 * r1);
                near_rel(PROP, "open lathe volume", json_num(&v["signed_volume"]), want, 1e-4, 1e-6);
            }
            near(PROP, "lathe z min", bmin[2], 0.0, 1e-4);
            near(PROP, "lathe z max", bmax[2], h, 1e-4);
            assert_inside_radius(PROP, "lathe", bmin, bmax, r1, n);
        },
    )
    .check();
}

const SWEEP_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let wx = baku.arg_f32("wx", 0.1)
    let wy = baku.arg_f32("wy", 0.15)
    let l = baku.arg_f32("l", 1.0)
    let mode = baku.arg_str("mode", "straight")
    if mode == "straight" {
        let _ = s.sweep("Sw", [-wx, -wy, wx, -wy, wx, wy, -wx, wy], [0.0, 0.0, 0.0, 0.0, 0.0, l])?
    } else {
        let _ = s.sweep("Sw", [-wx, -wy, wx, -wy, wx, wy, -wx, wy], [0.0, 0.0, 0.0, 0.0, 0.0, l, l * 0.5, 0.0, l])?
    }
}
"#;

/// P-BB-07D-S01-4: straight sweeps have exact prism volume and counts, while
/// a planar L-turn sweep stays watertight genus-0 with positive volume near
/// area times path length.
#[test]
fn t07d_s01_sweep_straight_volume_and_curved_manifold() {
    const PROP: &str = "P-BB-07D-S01-4";
    let sb = Sandbox::new("t07-s01-4").unwrap();
    bb_property(
        PROP,
        8,
        gens::tuple((
            gens::f32_range(0.02..=0.5),
            gens::f32_range(0.02..=0.5),
            gens::f32_range(0.2..=2.0),
        )),
        |_cx, val| {
            let (wx, wy, l) = val;
            let wx = round4(f64::from(wx));
            let wy = round4(f64::from(wy));
            let l = round4(f64::from(l));
            let args = [
                arg_f("wx", wx),
                arg_f("wy", wy),
                arg_f("l", l),
                arg_s("mode", "straight"),
            ];
            run_blood(&sb, "s", SWEEP_SCRIPT, true, &args, PROP);
            let v = inspect_mesh(&sb, "s", "Sw", PROP);
            assert_closed_shape(PROP, "straight sweep", &v, 8, 12, 0);
            near_rel(PROP, "straight sweep volume", json_num(&v["signed_volume"]), 4.0 * wx * wy * l, 1e-4, 1e-6);
            let bmin = json_vec3(&v["bbox"]["min"]);
            let bmax = json_vec3(&v["bbox"]["max"]);
            let want_min = [-wx, -wy, 0.0];
            let want_max = [wx, wy, l];
            for axis in 0..3 {
                near(PROP, "sweep bbox min", bmin[axis], want_min[axis], 1e-4);
                near(PROP, "sweep bbox max", bmax[axis], want_max[axis], 1e-4);
            }
        },
    )
    .check();

    let wx = 0.1;
    let wy = 0.15;
    let l = 1.0;
    let args = [
        arg_f("wx", wx),
        arg_f("wy", wy),
        arg_f("l", l),
        arg_s("mode", "curved"),
    ];
    run_blood(&sb, "s", SWEEP_SCRIPT, true, &args, PROP);
    let v = inspect_mesh(&sb, "s", "Sw", PROP);
    assert_closed_shape(PROP, "curved sweep", &v, 12, 20, 0);
    let vol = json_num(&v["signed_volume"]);
    let path_len = l + 0.5 * l;
    // A 90-degree turn puts the middle cross-section on the bisector, so each
    // segment's averaged projected area shrinks by (1 + cos 45 degrees) / 2.
    let corner_factor = 0.5 * (1.0 + (PI * 0.25).cos());
    let approx = 4.0 * wx * wy * path_len * corner_factor;
    assert!(
        (vol - approx).abs() / approx <= 0.01,
        "{PROP}: curved sweep volume {vol} not within 1% of {approx}"
    );
    let bmin = json_vec3(&v["bbox"]["min"]);
    let bmax = json_vec3(&v["bbox"]["max"]);
    let path_min = [0.0, 0.0, 0.0];
    let path_max = [0.5 * l, 0.0, l];
    let slack = wx.max(wy) * 2.0 + 1e-3;
    for axis in 0..3 {
        assert!(
            bmin[axis] <= path_min[axis] + 1e-4 && bmax[axis] >= path_max[axis] - 1e-4,
            "{PROP}: curved sweep bbox does not contain path on axis {axis}"
        );
        assert!(
            bmin[axis] >= path_min[axis] - slack && bmax[axis] <= path_max[axis] + slack,
            "{PROP}: curved sweep bbox axis {axis} exceeds section expansion"
        );
    }
}

const RBOX_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let bx = baku.arg_f32("bx", 1.0)
    let by = baku.arg_f32("by", 1.0)
    let bz = baku.arg_f32("bz", 1.0)
    let r = baku.arg_f32("r", 0.1)
    let n = baku.arg_u32("segs", 8u32)
    let _ = s.rounded_box("R", bx, by, bz, r, n)?
}
"#;

fn rbox_exact_volume(bx: f64, by: f64, bz: f64, r: f64) -> f64 {
    let a = bx - 2.0 * r;
    let b = by - 2.0 * r;
    let c = bz - 2.0 * r;
    a * b * c
        + 2.0 * r * (a * b + a * c + b * c)
        + PI * r * r * (a + b + c)
        + (4.0 / 3.0) * PI * r * r * r
}

/// P-BB-07D-S01-5: rounded box volume approaches the exact Minkowski-sum
/// formula from below as segments grow, with exact bbox and strict bevel-limit
/// rejection.
#[test]
fn t07d_s01_rounded_box_analytic_convergence_limits() {
    const PROP: &str = "P-BB-07D-S01-5";
    let sb = Sandbox::new("t07-s01-5").unwrap();
    bb_property(
        PROP,
        6,
        gens::tuple((
            gens::f32_range(0.4..=2.0),
            gens::f32_range(0.4..=2.0),
            gens::f32_range(0.4..=2.0),
            gens::f32_range(0.03..=0.42),
        )),
        |_cx, val| {
            let (bx, by, bz, frac) = val;
            let bx = round4(f64::from(bx));
            let by = round4(f64::from(by));
            let bz = round4(f64::from(bz));
            let min_side = bx.min(by).min(bz);
            let r = round4(f64::from(frac) * min_side * 0.5);
            assert!(r > 0.0 && 2.0 * r < min_side, "{PROP}: invalid generated r {r}");
            let args = [
                arg_f("bx", bx),
                arg_f("by", by),
                arg_f("bz", bz),
                arg_f("r", r),
                arg_u("segs", 8),
            ];
            run_blood(&sb, "s", RBOX_SCRIPT, true, &args, PROP);
            let v = inspect_mesh(&sb, "s", "R", PROP);
            assert_closed_genus(PROP, "rounded box", &v, 0);
            let bmin = json_vec3(&v["bbox"]["min"]);
            let bmax = json_vec3(&v["bbox"]["max"]);
            let dims = [bx, by, bz];
            for axis in 0..3 {
                near(PROP, "rbox bbox min", bmin[axis], -dims[axis] * 0.5, 1e-4);
                near(PROP, "rbox bbox max", bmax[axis], dims[axis] * 0.5, 1e-4);
            }
            let exact = rbox_exact_volume(bx, by, bz, r);
            let vol = json_num(&v["signed_volume"]);
            assert!(
                vol > 0.0 && vol <= exact * (1.0 + 1e-3),
                "{PROP}: rounded box volume {vol} exceeds exact {exact}"
            );
            let rel_err = (exact - vol) / exact;
            assert!(
                rel_err <= 0.01,
                "{PROP}: rounded box segments=8 error {rel_err} exceeds 1%"
            );
        },
    )
    .check();

    let mut prev = 0.0;
    let exact_unit = rbox_exact_volume(1.0, 1.0, 1.0, 0.1);
    for segs in [2u32, 3, 4, 6, 8, 12] {
        let args = [
            arg_f("bx", 1.0),
            arg_f("by", 1.0),
            arg_f("bz", 1.0),
            arg_f("r", 0.1),
            arg_u("segs", segs),
        ];
        run_blood(&sb, "s", RBOX_SCRIPT, true, &args, PROP);
        let v = inspect_mesh(&sb, "s", "R", PROP);
        assert_closed_genus(PROP, "rounded box sequence", &v, 0);
        let vol = json_num(&v["signed_volume"]);
        assert!(
            vol + 1e-5 >= prev,
            "{PROP}: volume decreased at segments {segs}: {vol} < {prev}"
        );
        assert!(
            vol <= exact_unit * (1.0 + 1e-3),
            "{PROP}: segments {segs} volume {vol} exceeds exact {exact_unit}"
        );
        if segs == 12 {
            let rel_err = (exact_unit - vol) / exact_unit;
            assert!(
                rel_err <= 0.01,
                "{PROP}: segments 12 error {rel_err} exceeds 1%"
            );
        }
        prev = vol;
    }

    for (bx, by, bz, r, segs) in [
        (1.0, 1.0, 1.0, 0.0, 8u32),
        (1.0, 1.0, 1.0, 0.5, 8),
        (1.0, 1.0, 1.0, 0.6, 8),
        (1.0, 1.0, 1.0, 0.1, 0),
        (2.0, 1.0, 0.4, 0.2, 8),
    ] {
        let args = [
            arg_f("bx", bx),
            arg_f("by", by),
            arg_f("bz", bz),
            arg_f("r", r),
            arg_u("segs", segs),
        ];
        run_blood_err(&sb, "s", RBOX_SCRIPT, true, &args, PROP);
    }
    let args = [
        arg_f("bx", 2.0),
        arg_f("by", 1.0),
        arg_f("bz", 0.4),
        arg_f("r", 0.19),
        arg_u("segs", 8),
    ];
    run_blood(&sb, "s", RBOX_SCRIPT, true, &args, PROP);
    let v = inspect_mesh(&sb, "s", "R", PROP);
    assert_closed_genus(PROP, "non-cube rounded box", &v, 0);
}

const CONTRACT_SCRIPT: &str = r#"use baku;

priv fn say(line: str) needs { std.sys.Stdio } {
    std.sys.Stdio.write_out(std.bytes.of_str("${line}\n")) ?? ()
}

pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let m = s.material("Steel", baku.pbr(0.7, 0.7, 0.7, 0.5, 0.3))?
    let o = s.mesh("Dyn",
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        [0u32, 2u32, 1u32, 0u32, 1u32, 3u32, 1u32, 2u32, 3u32, 2u32, 0u32, 3u32])?.mat(m)?.at(1.0, 2.0, 3.0)?.scale(2.0, 2.0, 2.0)?
    let b = o.read_mesh()?
    let dp = b.info.points
    let dc = b.info.corners
    let df = b.info.faces
    let dt = b.info.triangles
    let dpl = b.positions.len()
    let dfol = b.face_offsets.len()
    let dfo0 = b.face_offsets[0]
    let dfo4 = b.face_offsets[4]
    let dcpl = b.corner_points.len()
    let dtrl = b.triangles.len()
    let dtfl = b.triangle_faces.len()
    let dfml = b.face_materials.len()
    let dfm0 = b.face_materials[0]
    let dffl = b.face_flat.len()
    let dff0 = b.face_flat[0]
    let dmw0 = b.info.matrix_world[0]
    let dmw5 = b.info.matrix_world[5]
    let dmw10 = b.info.matrix_world[10]
    let dmw12 = b.info.matrix_world[12]
    let dmw13 = b.info.matrix_world[13]
    let dmw14 = b.info.matrix_world[14]
    say("DP ${dp}")
    say("DC ${dc}")
    say("DF ${df}")
    say("DT ${dt}")
    say("DPL ${dpl}")
    say("DFOL ${dfol}")
    say("DFO0 ${dfo0}")
    say("DFO4 ${dfo4}")
    say("DCPL ${dcpl}")
    say("DTRL ${dtrl}")
    say("DTFL ${dtfl}")
    say("DFML ${dfml}")
    say("DFM0 ${dfm0}")
    say("DFFL ${dffl}")
    say("DFF0 ${dff0}")
    say("DMW0 ${dmw0}")
    say("DMW5 ${dmw5}")
    say("DMW10 ${dmw10}")
    say("DMW12 ${dmw12}")
    say("DMW13 ${dmw13}")
    say("DMW14 ${dmw14}")
    let _ = o.update_mesh([0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0], [], [])?
    let a = o.read_mesh()?
    let ap = a.info.points
    let at = a.info.triangles
    let ax3 = a.positions[3]
    let am0 = a.face_materials[0]
    let amw12 = a.info.matrix_world[12]
    say("AP ${ap}")
    say("AT ${at}")
    say("AX3 ${ax3}")
    say("AM0 ${am0}")
    say("AMW12 ${amw12}")
    let cube_xyz: [f32] = [-0.5, -0.5, -0.5, 0.5, -0.5, -0.5, 0.5, 0.5, -0.5, -0.5, 0.5, -0.5, -0.5, -0.5, 0.5, 0.5, -0.5, 0.5, 0.5, 0.5, 0.5, -0.5, 0.5, 0.5]
    let cube_idx: [u32] = [0u32, 3u32, 2u32, 0u32, 2u32, 1u32, 4u32, 5u32, 6u32, 4u32, 6u32, 7u32, 0u32, 1u32, 5u32, 0u32, 5u32, 4u32, 1u32, 2u32, 6u32, 1u32, 6u32, 5u32, 2u32, 3u32, 7u32, 2u32, 7u32, 6u32, 3u32, 0u32, 4u32, 3u32, 4u32, 7u32]
    let _ = o.update_mesh(cube_xyz, [], cube_idx)?
    let c = o.read_mesh()?
    let cp = c.info.points
    let ct = c.info.triangles
    let cfml = c.face_materials.len()
    let cfm0 = c.face_materials[0]
    let cmw12 = c.info.matrix_world[12]
    say("CP ${cp}")
    say("CT ${ct}")
    say("CFML ${cfml}")
    say("CFM0 ${cfm0}")
    say("CMW12 ${cmw12}")
    let sub = s.box("Sub", 1.0, 1.0, 1.0)?.add_modifier("S", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: 1u32 })?
    let sub_base = sub.read_mesh()?
    let sub_eval = sub.read_evaluated_mesh()?
    let sbt = sub_base.info.triangles
    let set = sub_eval.info.triangles
    let sep = sub_eval.info.points
    let sepl = sub_eval.positions.len()
    say("SBT ${sbt}")
    say("SET ${set}")
    say("SEP ${sep}")
    say("SEPL ${sepl}")
    let _ = s.box("Mirror", 1.0, 1.0, 1.0)?.scale(-2.0, 2.0, 2.0)?
    let anim = s.box("Anim", 1.0, 1.0, 1.0)?.key_loc(1u32, 0.0, 0.0, 0.0)?.key_loc(10u32, 5.0, 0.0, 0.0)?
    let _ = anim.update_mesh(cube_xyz, [], cube_idx)?
}
"#;

/// P-BB-07D-S01-6: Blood read/update mesh contract, material/keyframe
/// preservation, evaluated modifiers, normals, Euler topology, and
/// world-space negative-determinant winding flip.
#[test]
fn t07d_s01_read_update_mesh_and_world_winding_contract() {
    const PROP: &str = "P-BB-07D-S01-6";
    let sb = Sandbox::new("t07-s01-6").unwrap();
    let res = run_blood(&sb, "s", CONTRACT_SCRIPT, true, &[], PROP);
    let stdout = blood_stdout(&res);

    out_near(stdout, "DP", 4.0, 0.0);
    out_near(stdout, "DC", 12.0, 0.0);
    out_near(stdout, "DF", 4.0, 0.0);
    out_near(stdout, "DT", 4.0, 0.0);
    out_near(stdout, "DPL", 12.0, 0.0);
    out_near(stdout, "DFOL", 5.0, 0.0);
    out_near(stdout, "DFO0", 0.0, 0.0);
    out_near(stdout, "DFO4", 12.0, 0.0);
    out_near(stdout, "DCPL", 12.0, 0.0);
    out_near(stdout, "DTRL", 12.0, 0.0);
    out_near(stdout, "DTFL", 4.0, 0.0);
    out_near(stdout, "DFML", 4.0, 0.0);
    out_near(stdout, "DFM0", 0.0, 0.0);
    out_near(stdout, "DFFL", 4.0, 0.0);
    out_near(stdout, "DFF0", 1.0, 0.0);
    out_near(stdout, "DMW0", 2.0, 1e-5);
    out_near(stdout, "DMW5", 2.0, 1e-5);
    out_near(stdout, "DMW10", 2.0, 1e-5);
    out_near(stdout, "DMW12", 1.0, 1e-5);
    out_near(stdout, "DMW13", 2.0, 1e-5);
    out_near(stdout, "DMW14", 3.0, 1e-5);

    out_near(stdout, "AP", 4.0, 0.0);
    out_near(stdout, "AT", 4.0, 0.0);
    out_near(stdout, "AX3", 2.0, 1e-6);
    out_near(stdout, "AM0", 0.0, 0.0);
    out_near(stdout, "AMW12", 1.0, 1e-5);

    out_near(stdout, "CP", 8.0, 0.0);
    out_near(stdout, "CT", 12.0, 0.0);
    out_near(stdout, "CFML", 12.0, 0.0);
    out_near(stdout, "CFM0", 0.0, 0.0);
    out_near(stdout, "CMW12", 1.0, 1e-5);

    let sub_base_tris = out_f64(stdout, "SBT");
    let sub_eval_tris = out_f64(stdout, "SET");
    let sub_eval_points = out_f64(stdout, "SEP");
    let sub_eval_pos_len = out_f64(stdout, "SEPL");
    assert_eq!(sub_base_tris, 12.0, "{PROP}: base box triangles");
    assert!(sub_eval_tris > 12.0, "{PROP}: subsurf expands triangles");
    assert_eq!(
        sub_eval_pos_len,
        sub_eval_points * 3.0,
        "{PROP}: evaluated positions length matches point count"
    );

    let dyn_v = inspect_mesh(&sb, "s", "Dyn", PROP);
    assert_closed_shape(PROP, "Dyn cube", &dyn_v, 8, 12, 0);
    near_rel(PROP, "Dyn volume", json_num(&dyn_v["signed_volume"]), 8.0, 1e-3, 1e-5);
    let dmin = json_vec3(&dyn_v["bbox"]["min"]);
    let dmax = json_vec3(&dyn_v["bbox"]["max"]);
    let want_min = [0.0, 1.0, 2.0];
    let want_max = [2.0, 3.0, 4.0];
    for axis in 0..3 {
        near(PROP, "Dyn bbox min", dmin[axis], want_min[axis], 1e-3);
        near(PROP, "Dyn bbox max", dmax[axis], want_max[axis], 1e-3);
    }

    let dyn_obj = rpc_ok(
        &sb,
        "s",
        "scene.object_inspect",
        json!({"name": "Dyn"}),
        PROP,
    );
    let mats = dyn_obj["materials"]
        .as_array()
        .unwrap_or_else(|| panic!("{PROP}: Dyn materials not array: {dyn_obj}"));
    assert_eq!(mats.len(), 1, "{PROP}: Dyn material slots");
    assert_eq!(mats[0].as_str(), Some("Steel"), "{PROP}: Dyn material slot 0");

    let mirror_v = inspect_mesh(&sb, "s", "Mirror", PROP);
    assert_closed_shape(PROP, "mirrored box", &mirror_v, 8, 12, 0);
    near_rel(
        PROP,
        "mirrored box volume",
        json_num(&mirror_v["signed_volume"]),
        8.0,
        1e-4,
        1e-6,
    );
    let mmin = json_vec3(&mirror_v["bbox"]["min"]);
    let mmax = json_vec3(&mirror_v["bbox"]["max"]);
    for axis in 0..3 {
        near(PROP, "mirror bbox min", mmin[axis], -1.0, 1e-4);
        near(PROP, "mirror bbox max", mmax[axis], 1.0, 1e-4);
    }

    let sub_v = inspect_mesh(&sb, "s", "Sub", PROP);
    assert_closed_genus(PROP, "Sub sublattice", &sub_v, 0);
    near(
        PROP,
        "Sub triangles match evaluated read_mesh",
        count(&sub_v, "triangles") as f64,
        sub_eval_tris,
        0.0,
    );

    for (frame, want_x) in [(10i64, 5.0), (1, 0.0)] {
        let anim = rpc_ok(
            &sb,
            "s",
            "scene.object_inspect",
            json!({"name": "Anim", "frame": frame}),
            PROP,
        );
        let loc = json_vec3(&anim["transform"]["location"]);
        near(PROP, "Anim keyed x", loc[0], want_x, 1e-4);
        near(PROP, "Anim keyed y", loc[1], 0.0, 1e-4);
        near(PROP, "Anim keyed z", loc[2], 0.0, 1e-4);
    }

    let ev = rpc_ok(
        &sb,
        "s",
        "mesh.evaluate",
        json!({"objects": ["Dyn"], "solver": "BLENDER"}),
        PROP,
    );
    let rows = ev["results"]
        .as_array()
        .unwrap_or_else(|| panic!("{PROP}: mesh.evaluate results missing: {ev}"));
    assert_eq!(rows.len(), 1, "{PROP}: mesh.evaluate row count");
    let row = &rows[0];
    let pos_json = row["positions"]
        .as_array()
        .unwrap_or_else(|| panic!("{PROP}: positions missing: {row}"));
    let norm_json = row["normals"]
        .as_array()
        .unwrap_or_else(|| panic!("{PROP}: normals missing: {row}"));
    let face_json = row["faces"]
        .as_array()
        .unwrap_or_else(|| panic!("{PROP}: faces missing: {row}"));
    let pts: Vec<[f64; 3]> = pos_json.iter().map(json_vec3).collect();
    let norms: Vec<[f64; 3]> = norm_json.iter().map(json_vec3).collect();
    assert_eq!(norms.len(), pts.len(), "{PROP}: normal count matches position count");
    for (p, n) in pts.iter().zip(&norms) {
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        near(PROP, "evaluated normal length", len, 1.0, 1e-4);
        let dot = n[0] * p[0] + n[1] * p[1] + n[2] * p[2];
        assert!(
            dot > 0.1,
            "{PROP}: normal {n:?} not outward at local position {p:?} (dot {dot})"
        );
    }

    let mut vertex_ids: HashMap<(i64, i64, i64), usize> = HashMap::new();
    let mut edges: HashSet<(usize, usize)> = HashSet::new();
    for face in face_json {
        let ids: Vec<usize> = face
            .as_array()
            .unwrap_or_else(|| panic!("{PROP}: face not array: {face}"))
            .iter()
            .map(|idx| {
                let vi = idx.as_u64().unwrap_or_else(|| panic!("{PROP}: bad index {idx}")) as usize;
                let p = pts[vi];
                let key = (
                    (p[0] * 10000.0).round() as i64,
                    (p[1] * 10000.0).round() as i64,
                    (p[2] * 10000.0).round() as i64,
                );
                let next = vertex_ids.len();
                *vertex_ids.entry(key).or_insert(next)
            })
            .collect();
        assert!(ids.len() >= 3, "{PROP}: degenerate face {ids:?}");
        for i in 0..ids.len() {
            let a = ids[i];
            let b = ids[(i + 1) % ids.len()];
            let edge = if a < b { (a, b) } else { (b, a) };
            edges.insert(edge);
        }
    }
    let v_count = vertex_ids.len();
    let e_count = edges.len();
    let f_count = face_json.len();
    assert_eq!(v_count, 8, "{PROP}: evaluated cube unique vertices");
    assert_eq!(e_count, 18, "{PROP}: evaluated cube unique edges");
    assert_eq!(f_count, 12, "{PROP}: evaluated cube faces");
    assert_eq!(
        v_count as i64 - e_count as i64 + f_count as i64,
        2,
        "{PROP}: evaluated cube Euler characteristic V-E+F"
    );
}
