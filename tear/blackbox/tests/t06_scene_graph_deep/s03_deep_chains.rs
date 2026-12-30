//! T06 deep scene-graph track T06-03: depth 3-8 parent chains, a 15-node
//! binary-tree parent forest, root and mid-chain transform edit propagation,
//! cycle rejection atomicity (lengths 1/2/5/8), and depth-8 .blend save/reopen
//! parity with a post-reopen live edit.

use crate::common::{
    arg_f, arg_u, dmat4_near, find_object, fmt_f64, frame_row, json_mat4_row_major, json_vec3,
    local_trs_dmat4, near, rpc_ok, run_blood, run_blood_err, scene_names, vec3_near,
    world_aabb_dmat4,
};
use ba_tear_bb::oracles::read_blend;
use ba_tear_bb::{CmdOut, Sandbox, bb_property};
use glam::DMat4;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use tear_pbt::prelude::*;

const LOCAL_TOL: f64 = 5e-4;
const MAT_TOL: f64 = 3e-3;
const BBOX_TOL: f64 = 2e-3;
const HALF_EXTENTS: [f64; 3] = [0.5, 0.5, 0.5];

#[derive(Clone, Copy)]
struct Trs {
    loc: [f64; 3],
    rot: [f64; 3],
    scale: [f64; 3],
}

impl Trs {
    fn local(&self) -> DMat4 {
        local_trs_dmat4(self.loc, self.rot, self.scale)
    }
}

type TrsTuple = ((f32, f32, f32), (f32, f32, f32), (f32, f32, f32));

fn r4(value: f32) -> f64 {
    (f64::from(value) * 10_000.0).round() / 10_000.0
}

fn decode_trs(slot: &TrsTuple) -> Trs {
    Trs {
        loc: [r4(slot.0.0), r4(slot.0.1), r4(slot.0.2)],
        rot: [r4(slot.1.0), r4(slot.1.1), r4(slot.1.2)],
        scale: [r4(slot.2.0), r4(slot.2.1), r4(slot.2.2)],
    }
}

fn chain_worlds(locals: &[Trs]) -> Vec<DMat4> {
    let mut worlds = Vec::with_capacity(locals.len());
    let mut acc = DMat4::IDENTITY;
    for local in locals {
        acc *= local.local();
        worlds.push(acc);
    }
    worlds
}

fn tree_worlds(locals: &[Trs]) -> Vec<DMat4> {
    let mut worlds = Vec::with_capacity(locals.len());
    for (i, local) in locals.iter().enumerate() {
        let parent_world = if i == 0 {
            DMat4::IDENTITY
        } else {
            worlds[(i - 1) / 2]
        };
        worlds.push(parent_world * local.local());
    }
    worlds
}

fn matrix_max_diff(a: &DMat4, b: &DMat4) -> f64 {
    let ac = a.to_cols_array_2d();
    let bc = b.to_cols_array_2d();
    let mut worst = 0.0f64;
    for (ac_col, bc_col) in ac.iter().zip(bc.iter()) {
        for (x, y) in ac_col.iter().zip(bc_col.iter()) {
            worst = worst.max((x - y).abs());
        }
    }
    worst
}

fn names(prefix: &str, count: usize) -> Vec<String> {
    (0..count).map(|i| format!("{prefix}{i}")).collect()
}

fn chain8_locals() -> Vec<Trs> {
    vec![
        Trs {
            loc: [0.25, -0.5, 0.75],
            rot: [0.2, -0.1, 0.3],
            scale: [1.0, 1.25, 0.8],
        },
        Trs {
            loc: [-0.4, 0.3, 0.2],
            rot: [-0.15, 0.25, 0.1],
            scale: [0.9, 1.1, 1.2],
        },
        Trs {
            loc: [0.5, 0.4, -0.3],
            rot: [0.3, 0.2, -0.2],
            scale: [1.2, 0.8, 1.0],
        },
        Trs {
            loc: [-0.3, -0.6, 0.45],
            rot: [-0.25, 0.15, 0.35],
            scale: [0.75, 1.0, 1.15],
        },
        Trs {
            loc: [0.6, 0.2, 0.1],
            rot: [0.1, -0.3, 0.25],
            scale: [1.1, 0.9, 0.85],
        },
        Trs {
            loc: [-0.2, 0.55, -0.5],
            rot: [0.35, 0.1, -0.15],
            scale: [0.8, 1.2, 1.05],
        },
        Trs {
            loc: [0.35, -0.45, 0.6],
            rot: [-0.2, 0.3, 0.2],
            scale: [1.05, 0.75, 1.25],
        },
        Trs {
            loc: [-0.55, 0.15, 0.25],
            rot: [0.15, -0.25, 0.4],
            scale: [0.95, 1.15, 0.7],
        },
    ]
}

fn tree_locals() -> Vec<Trs> {
    let round4 = |v: f64| (v * 10_000.0).round() / 10_000.0;
    (0..15usize)
        .map(|i| Trs {
            loc: [
                round4(0.25 * ((i % 5) as f64) - 0.5),
                round4(0.2 * (((i + 1) % 7) as f64) - 0.6),
                round4(0.15 * ((i % 4) as f64) - 0.2),
            ],
            rot: [
                round4(0.1 * ((i % 6) as f64) - 0.25),
                round4(0.08 * (((i + 2) % 5) as f64) - 0.16),
                round4(0.12 * ((i % 7) as f64) - 0.3),
            ],
            scale: [
                round4(0.85 + 0.05 * ((i % 4) as f64)),
                round4(0.9 + 0.04 * (((i + 1) % 3) as f64)),
                round4(0.8 + 0.06 * (((i + 2) % 5) as f64)),
            ],
        })
        .collect()
}

fn chain_script(prefix: &str, locals: &[Trs], save: Option<&str>) -> String {
    let mut out = String::from(
        "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n",
    );
    for (i, trs) in locals.iter().enumerate() {
        out.push_str(&format!(
            "    let n{i} = s.box(\"{prefix}{i}\", 1.0, 1.0, 1.0)?.at({}, {}, {})?.rot({}, {}, {})?.scale({}, {}, {})?\n",
            fmt_f64(trs.loc[0]),
            fmt_f64(trs.loc[1]),
            fmt_f64(trs.loc[2]),
            fmt_f64(trs.rot[0]),
            fmt_f64(trs.rot[1]),
            fmt_f64(trs.rot[2]),
            fmt_f64(trs.scale[0]),
            fmt_f64(trs.scale[1]),
            fmt_f64(trs.scale[2]),
        ));
    }
    for i in 1..locals.len() {
        out.push_str(&format!("    let _ = n{i}.parent(n{})?\n", i - 1));
    }
    if let Some(path) = save {
        out.push_str(&format!("    s.save_blend_current(\"{path}\")?\n"));
    }
    out.push_str("}\n");
    out
}

fn binary_tree_script(locals: &[Trs]) -> String {
    let mut out = String::from(
        "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n",
    );
    for (i, trs) in locals.iter().enumerate() {
        out.push_str(&format!(
            "    let n{i} = s.box(\"N{i}\", 1.0, 1.0, 1.0)?.at({}, {}, {})?.rot({}, {}, {})?.scale({}, {}, {})?\n",
            fmt_f64(trs.loc[0]),
            fmt_f64(trs.loc[1]),
            fmt_f64(trs.loc[2]),
            fmt_f64(trs.rot[0]),
            fmt_f64(trs.rot[1]),
            fmt_f64(trs.rot[2]),
            fmt_f64(trs.scale[0]),
            fmt_f64(trs.scale[1]),
            fmt_f64(trs.scale[2]),
        ));
    }
    for i in 1..locals.len() {
        out.push_str(&format!("    let _ = n{i}.parent(n{})?\n", (i - 1) / 2));
    }
    out.push_str("}\n");
    out
}

fn edit_script(name: &str, trs: &Trs) -> String {
    format!(
        "use baku;\npub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{\n    let e = s.object(\"{name}\")?\n    let _ = e.at({}, {}, {})?.rot({}, {}, {})?.scale({}, {}, {})?\n}}\n",
        fmt_f64(trs.loc[0]),
        fmt_f64(trs.loc[1]),
        fmt_f64(trs.loc[2]),
        fmt_f64(trs.rot[0]),
        fmt_f64(trs.rot[1]),
        fmt_f64(trs.rot[2]),
        fmt_f64(trs.scale[0]),
        fmt_f64(trs.scale[1]),
        fmt_f64(trs.scale[2]),
    )
}

fn parent_script(child: &str, target: &str) -> String {
    format!(
        "use baku;\npub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{\n    let a = s.object(\"{child}\")?\n    let b = s.object(\"{target}\")?\n    let _ = a.parent(b)?\n}}\n"
    )
}

const CAUGHT_CYCLE_SCRIPT: &str = "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let c7 = s.object(\"C7\")?\n    let _ = c7.at(0.75, -1.25, 0.5)?\n    let c2 = s.object(\"C2\")?\n    let c6 = s.object(\"C6\")?\n    let status = try { c2.parent(c6)?; baku.BA_OK } catch { baku.BaError { status } => status }\n    if status != baku.BA_INVALID_ARGUMENT {\n        fail baku.BaError { status: baku.BA_ENGINE, said: \"parent cycle must be rejected with BA_INVALID_ARGUMENT\" }\n    }\n}\n";

const ROLLBACK_CYCLE_SCRIPT: &str = "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let c7 = s.object(\"C7\")?\n    let _ = c7.at(9.0, 9.0, 9.0)?\n    let c2 = s.object(\"C2\")?\n    let c6 = s.object(\"C6\")?\n    let _ = c2.parent(c6)?\n}\n";

fn pbt_depth8_script() -> String {
    let mut out = String::from(
        "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n",
    );
    for i in 0..8 {
        for field in ["x", "y", "z", "rx", "ry", "rz", "sx", "sy", "sz"] {
            out.push_str(&format!(
                "    let p{i}{field} = baku.arg_f32(\"p{i}{field}\", 0.0)\n"
            ));
        }
    }
    for field in [
        "ex", "ey", "ez", "erx", "ery", "erz", "esx", "esy", "esz",
    ] {
        out.push_str(&format!(
            "    let {field} = baku.arg_f32(\"{field}\", 0.0)\n"
        ));
    }
    out.push_str("    let mid = baku.arg_u32(\"mid\", 0u32)\n");
    for i in 0..8 {
        out.push_str(&format!(
            "    let n{i} = s.box(\"P{i}\", 1.0, 1.0, 1.0)?.at(p{i}x, p{i}y, p{i}z)?.rot(p{i}rx, p{i}ry, p{i}rz)?.scale(p{i}sx, p{i}sy, p{i}sz)?\n"
        ));
    }
    for i in 1..8 {
        out.push_str(&format!("    let _ = n{i}.parent(n{})?\n", i - 1));
    }
    for i in 0..8 {
        out.push_str(&format!(
            "    if mid == {i}u32 {{\n        let _ = n{i}.at(ex, ey, ez)?.rot(erx, ery, erz)?.scale(esx, esy, esz)?\n    }}\n"
        ));
    }
    out.push_str("}\n");
    out
}

fn expect_code(out: &CmdOut, code: &str, prop: &str) {
    assert_eq!(
        out.err_code().as_deref(),
        Some(code),
        "{prop}: expected error code {code}\n{}",
        out.summary()
    );
}

fn inspect_rows(sb: &Sandbox, session: &str, names: &[String], prop: &str) -> Value {
    rpc_ok(
        sb,
        session,
        "scene.object_inspect",
        json!({ "objects": names, "frames": [1] }),
        prop,
    )
}

fn inspect_detail(sb: &Sandbox, session: &str, prop: &str) -> Value {
    rpc_ok(sb, session, "scene.inspect", json!({ "detail": true }), prop)
}

fn parent_forest(overview: &Value) -> BTreeMap<String, BTreeSet<String>> {
    let mut out = BTreeMap::new();
    if let Some(entries) = overview.get("parents").and_then(Value::as_array) {
        for entry in entries {
            if let Some(name) = entry.get("name").and_then(Value::as_str) {
                let children = entry
                    .get("children")
                    .and_then(Value::as_array)
                    .map(|items| {
                        items
                            .iter()
                            .filter_map(Value::as_str)
                            .map(str::to_owned)
                            .collect::<BTreeSet<_>>()
                    })
                    .unwrap_or_default();
                out.insert(name.to_owned(), children);
            }
        }
    }
    out
}

fn chain_forest(names: &[String]) -> BTreeMap<String, BTreeSet<String>> {
    let mut out = BTreeMap::new();
    for window in names.windows(2) {
        out.insert(window[0].clone(), BTreeSet::from([window[1].clone()]));
    }
    out
}

fn expected_chain_parents(names: &[String]) -> BTreeMap<String, Option<String>> {
    names
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let parent = if i == 0 {
                None
            } else {
                Some(names[i - 1].clone())
            };
            (name.clone(), parent)
        })
        .collect()
}

fn detail_parents(detail: &Value) -> BTreeMap<String, Option<String>> {
    let mut out = BTreeMap::new();
    if let Some(rows) = detail.get("objects").and_then(Value::as_array) {
        for row in rows {
            if let Some(name) = row.get("name").and_then(Value::as_str) {
                let parent = row.get("parent").and_then(Value::as_str).map(str::to_owned);
                out.insert(name.to_owned(), parent);
            }
        }
    }
    out
}

fn assert_row_locals(prop: &str, what: &str, row: &Value, trs: &Trs, tol: f64) {
    vec3_near(
        prop,
        &format!("{what}.local_location"),
        json_vec3(&row["local_location"]),
        trs.loc,
        tol,
    );
    vec3_near(
        prop,
        &format!("{what}.local_rotation_euler"),
        json_vec3(&row["local_rotation_euler"]),
        trs.rot,
        tol,
    );
    vec3_near(
        prop,
        &format!("{what}.local_scale"),
        json_vec3(&row["local_scale"]),
        trs.scale,
        tol,
    );
}

fn row_world(prop: &str, what: &str, row: &Value) -> DMat4 {
    json_mat4_row_major(prop, &format!("{what}.matrix_world"), &row["matrix_world"])
}

fn assert_row_world(prop: &str, what: &str, row: &Value, want: &DMat4, tol: f64) {
    let got = row_world(prop, what, row);
    dmat4_near(prop, &format!("{what}.matrix_world"), &got, want, tol);
}

fn assert_row_bbox(prop: &str, what: &str, row: &Value, world: &DMat4, tol: f64) {
    let (lo, hi) = world_aabb_dmat4(
        [-HALF_EXTENTS[0], -HALF_EXTENTS[1], -HALF_EXTENTS[2]],
        HALF_EXTENTS,
        world,
    );
    vec3_near(
        prop,
        &format!("{what}.world_bbox.min"),
        json_vec3(&row["world_bbox"]["min"]),
        lo,
        tol,
    );
    vec3_near(
        prop,
        &format!("{what}.world_bbox.max"),
        json_vec3(&row["world_bbox"]["max"]),
        hi,
        tol,
    );
}

fn assert_rows_against(
    prop: &str,
    names: &[String],
    rows: &Value,
    locals: &[Trs],
    worlds: &[DMat4],
    world_tol: f64,
) {
    assert_eq!(names.len(), locals.len(), "{prop}: names/locals mismatch");
    assert_eq!(names.len(), worlds.len(), "{prop}: names/worlds mismatch");
    let frame = frame_row(rows, 1);
    let objects = &frame["objects"];
    for (i, name) in names.iter().enumerate() {
        let row = find_object(objects, name);
        assert_row_locals(prop, name, row, &locals[i], LOCAL_TOL);
        assert_row_world(prop, name, row, &worlds[i], world_tol);
        assert_row_bbox(prop, name, row, &worlds[i], BBOX_TOL);
    }
}

fn assert_row_vec(prop: &str, what: &str, got: [f64; 3], want: [f64; 3], tol: f64) {
    vec3_near(prop, what, got, want, tol);
}

// ---------------------------------------------------------------------------
// P-BB-06D-S03-1: depth-8 chain root and mid-chain edit propagation
// ---------------------------------------------------------------------------

#[test]
fn t06d_s03_depth8_root_mid_edit_propagation() {
    let prop = "P-BB-06D-S03-1";
    let sb = Sandbox::new("t06-s03-1").expect("sandbox");
    let session = "s";
    let names = names("P", 8);
    let locals = chain8_locals();
    run_blood(
        &sb,
        session,
        &chain_script("P", &locals, None),
        true,
        &[],
        prop,
    );

    let baseline = inspect_rows(&sb, session, &names, prop);
    let baseline_worlds = chain_worlds(&locals);
    assert_rows_against(prop, &names, &baseline, &locals, &baseline_worlds, MAT_TOL);
    let baseline_overview = rpc_ok(&sb, session, "scene.inspect", json!({}), prop);
    let forest = chain_forest(&names);
    assert_eq!(
        parent_forest(&baseline_overview),
        forest,
        "{prop}: initial parent forest"
    );
    let expected_parents = expected_chain_parents(&names);
    assert_eq!(
        detail_parents(&inspect_detail(&sb, session, prop)),
        expected_parents,
        "{prop}: initial parent links"
    );

    // Root edit: every descendant world matrix must recompute from the new W0.
    let root_edit = Trs {
        loc: [1.25, -0.5, 0.75],
        rot: [0.2, -0.3, 0.4],
        scale: [1.5, 0.75, 2.0],
    };
    run_blood(
        &sb,
        session,
        &edit_script("P0", &root_edit),
        false,
        &[],
        prop,
    );
    let mut locals_root = locals.clone();
    locals_root[0] = root_edit;
    let root_worlds = chain_worlds(&locals_root);
    let after_root = inspect_rows(&sb, session, &names, prop);
    assert_rows_against(
        prop,
        &names,
        &after_root,
        &locals_root,
        &root_worlds,
        MAT_TOL,
    );
    let root_frame = frame_row(&after_root, 1);
    for i in 1..8 {
        let row = find_object(&root_frame["objects"], &names[i]);
        assert_row_locals(
            prop,
            &format!("{} post-root", names[i]),
            row,
            &locals[i],
            LOCAL_TOL,
        );
    }
    for i in 0..8 {
        let row = find_object(&root_frame["objects"], &names[i]);
        let got = row_world(prop, &names[i], row);
        let diff = matrix_max_diff(&got, &baseline_worlds[i]);
        assert!(
            diff > 1e-2,
            "{prop}: root edit must move {} world matrix (max diff {diff})",
            names[i]
        );
    }
    assert_eq!(
        parent_forest(&rpc_ok(&sb, session, "scene.inspect", json!({}), prop)),
        forest,
        "{prop}: parent forest unchanged by root edit"
    );
    assert_eq!(
        detail_parents(&inspect_detail(&sb, session, prop)),
        expected_parents,
        "{prop}: parent links unchanged by root edit"
    );

    // Mid-chain edit at P3: ancestors stay fixed, descendants follow P3.
    let mid_edit = Trs {
        loc: [-0.75, 1.5, 0.25],
        rot: [-0.4, 0.25, -0.35],
        scale: [0.5, 1.25, 0.8],
    };
    run_blood(
        &sb,
        session,
        &edit_script("P3", &mid_edit),
        false,
        &[],
        prop,
    );
    let mut locals_mid = locals_root.clone();
    locals_mid[3] = mid_edit;
    let mid_worlds = chain_worlds(&locals_mid);
    let after_mid = inspect_rows(&sb, session, &names, prop);
    assert_rows_against(
        prop,
        &names,
        &after_mid,
        &locals_mid,
        &mid_worlds,
        MAT_TOL,
    );
    let mid_frame = frame_row(&after_mid, 1);
    for name in names.iter().take(3) {
        let before = row_world(
            prop,
            &format!("{name} pre-mid"),
            find_object(&root_frame["objects"], name),
        );
        let after = row_world(
            prop,
            &format!("{name} post-mid"),
            find_object(&mid_frame["objects"], name),
        );
        near(
            prop,
            &format!("{name} unchanged by mid edit"),
            matrix_max_diff(&after, &before),
            0.0,
            1e-6,
        );
    }
    for i in 4..8 {
        let row = find_object(&mid_frame["objects"], &names[i]);
        assert_row_locals(
            prop,
            &format!("{} post-mid", names[i]),
            row,
            &locals[i],
            LOCAL_TOL,
        );
    }
    for i in 3..8 {
        let row = find_object(&mid_frame["objects"], &names[i]);
        let got = row_world(prop, &names[i], row);
        let diff = matrix_max_diff(&got, &root_worlds[i]);
        assert!(
            diff > 1e-2,
            "{prop}: P3 edit must change {} world matrix (max diff {diff})",
            names[i]
        );
    }
    assert_eq!(
        parent_forest(&rpc_ok(&sb, session, "scene.inspect", json!({}), prop)),
        forest,
        "{prop}: parent forest unchanged by mid edit"
    );
    assert_eq!(
        detail_parents(&inspect_detail(&sb, session, prop)),
        expected_parents,
        "{prop}: parent links unchanged by mid edit"
    );
}

// ---------------------------------------------------------------------------
// P-BB-06D-S03-2: 15-node complete binary parent forest and world oracle
// ---------------------------------------------------------------------------

#[test]
fn t06d_s03_binary_tree_15_parent_forest_world_oracle() {
    let prop = "P-BB-06D-S03-2";
    let sb = Sandbox::new("t06-s03-2").expect("sandbox");
    let session = "s";
    let names = names("N", 15);
    let locals = tree_locals();
    run_blood(&sb, session, &binary_tree_script(&locals), true, &[], prop);

    let mut expected_forest: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for p in 0..7usize {
        expected_forest.insert(
            format!("N{p}"),
            BTreeSet::from([format!("N{}", 2 * p + 1), format!("N{}", 2 * p + 2)]),
        );
    }
    let overview = rpc_ok(&sb, session, "scene.inspect", json!({}), prop);
    let forest = parent_forest(&overview);
    assert_eq!(forest, expected_forest, "{prop}: binary tree parent forest");
    for leaf_parent in 7..15usize {
        assert!(
            !forest.contains_key(&format!("N{leaf_parent}")),
            "{prop}: N{leaf_parent} has no children and must not be a parent key"
        );
    }

    let mut expected_parents: BTreeMap<String, Option<String>> = BTreeMap::new();
    expected_parents.insert("N0".to_owned(), None);
    for i in 1..15usize {
        expected_parents.insert(
            format!("N{i}"),
            Some(format!("N{}", (i - 1) / 2)),
        );
    }
    let detail = inspect_detail(&sb, session, prop);
    assert_eq!(
        detail_parents(&detail),
        expected_parents,
        "{prop}: binary tree parent links"
    );

    let baseline_rows = inspect_rows(&sb, session, &names, prop);
    let baseline_worlds = tree_worlds(&locals);
    assert_rows_against(
        prop,
        &names,
        &baseline_rows,
        &locals,
        &baseline_worlds,
        MAT_TOL,
    );

    // Root edit propagates to all 15 nodes.
    let root_edit = Trs {
        loc: [1.1, -0.6, 0.4],
        rot: [0.35, -0.2, 0.15],
        scale: [1.3, 0.7, 1.1],
    };
    run_blood(
        &sb,
        session,
        &edit_script("N0", &root_edit),
        false,
        &[],
        prop,
    );
    let mut locals_root = locals.clone();
    locals_root[0] = root_edit;
    let root_worlds = tree_worlds(&locals_root);
    let after_root = inspect_rows(&sb, session, &names, prop);
    assert_rows_against(
        prop,
        &names,
        &after_root,
        &locals_root,
        &root_worlds,
        MAT_TOL,
    );
    let root_frame = frame_row(&after_root, 1);
    for i in 0..15 {
        let row = find_object(&root_frame["objects"], &names[i]);
        let got = row_world(prop, &names[i], row);
        let diff = matrix_max_diff(&got, &baseline_worlds[i]);
        assert!(
            diff > 1e-2,
            "{prop}: N0 edit must move {} world matrix (max diff {diff})",
            names[i]
        );
    }
    for i in 1..15 {
        let row = find_object(&root_frame["objects"], &names[i]);
        assert_row_locals(
            prop,
            &format!("{} post-root", names[i]),
            row,
            &locals[i],
            LOCAL_TOL,
        );
    }

    // Mid-level subtree edit at N4 changes only {N4, N9, N10}.
    let n4_edit = Trs {
        loc: [-1.2, 0.9, 0.6],
        rot: [-0.45, 0.3, -0.25],
        scale: [0.6, 1.4, 0.9],
    };
    run_blood(
        &sb,
        session,
        &edit_script("N4", &n4_edit),
        false,
        &[],
        prop,
    );
    let mut locals_n4 = locals_root.clone();
    locals_n4[4] = n4_edit;
    let n4_worlds = tree_worlds(&locals_n4);
    let after_n4 = inspect_rows(&sb, session, &names, prop);
    assert_rows_against(
        prop,
        &names,
        &after_n4,
        &locals_n4,
        &n4_worlds,
        MAT_TOL,
    );
    let n4_frame = frame_row(&after_n4, 1);
    let subtree = [4usize, 9, 10];
    for (i, name) in names.iter().enumerate().take(15) {
        let before = row_world(
            prop,
            &format!("{name} pre-N4"),
            find_object(&root_frame["objects"], name),
        );
        let after = row_world(
            prop,
            &format!("{name} post-N4"),
            find_object(&n4_frame["objects"], name),
        );
        if subtree.contains(&i) {
            let diff = matrix_max_diff(&after, &before);
            assert!(
                diff > 1e-2,
                "{prop}: N4 edit must move {name} world matrix (max diff {diff})"
            );
        } else {
            near(
                prop,
                &format!("{name} unchanged by N4 edit"),
                matrix_max_diff(&after, &before),
                0.0,
                1e-6,
            );
        }
    }
    for i in [9usize, 10] {
        let row = find_object(&n4_frame["objects"], &names[i]);
        assert_row_locals(
            prop,
            &format!("{} post-N4", names[i]),
            row,
            &locals[i],
            LOCAL_TOL,
        );
    }
    let n4_row = find_object(&n4_frame["objects"], "N4");
    assert_row_locals(prop, "N4 post-N4", n4_row, &n4_edit, LOCAL_TOL);
    let n10_cols = n4_worlds[10].to_cols_array_2d();
    assert_row_vec(
        prop,
        "N10 post-N4 world location",
        json_vec3(&find_object(&n4_frame["objects"], "N10")["location"]),
        [n10_cols[3][0], n10_cols[3][1], n10_cols[3][2]],
        2e-3,
    );
    assert_eq!(
        parent_forest(&rpc_ok(&sb, session, "scene.inspect", json!({}), prop)),
        expected_forest,
        "{prop}: parent forest unchanged by edits"
    );
    assert_eq!(
        detail_parents(&inspect_detail(&sb, session, prop)),
        expected_parents,
        "{prop}: parent links unchanged by edits"
    );
    assert_eq!(root_worlds.len(), 15, "{prop}: oracle size");
}

// ---------------------------------------------------------------------------
// P-BB-06D-S03-3: cycles of length 1, 2, 5, 8 are rejected atomically
// ---------------------------------------------------------------------------

#[test]
fn t06d_s03_cycles_lengths_1_2_5_8_atomic_unchanged() {
    let prop = "P-BB-06D-S03-3";
    let sb = Sandbox::new("t06-s03-3").expect("sandbox");
    let session = "s";
    let names = names("C", 8);
    let locals = chain8_locals();
    run_blood(
        &sb,
        session,
        &chain_script("C", &locals, None),
        true,
        &[],
        prop,
    );

    let baseline_worlds = chain_worlds(&locals);
    let baseline_rows = inspect_rows(&sb, session, &names, prop);
    assert_rows_against(prop, &names, &baseline_rows, &locals, &baseline_worlds, MAT_TOL);
    let baseline_overview = rpc_ok(&sb, session, "scene.inspect", json!({}), prop);
    let baseline_detail = inspect_detail(&sb, session, prop);
    let forest = chain_forest(&names);
    assert_eq!(
        parent_forest(&baseline_overview),
        forest,
        "{prop}: initial parent forest"
    );
    let expected_parents = expected_chain_parents(&names);
    assert_eq!(
        detail_parents(&baseline_detail),
        expected_parents,
        "{prop}: initial parent links"
    );

    // Unhandled cycle attempts must fail with SCRIPT_ERROR and leave the scene
    // byte-for-byte unchanged.
    let attempts = [
        ("C4", "C4"), // self-parent, length 1
        ("C0", "C1"), // length 2
        ("C2", "C6"), // length 5
        ("C0", "C7"), // length 8
    ];
    for (child, target) in attempts {
        let out = run_blood_err(
            &sb,
            session,
            &parent_script(child, target),
            false,
            &[],
            prop,
        );
        expect_code(&out, "SCRIPT_ERROR", prop);
        assert_eq!(
            inspect_rows(&sb, session, &names, prop),
            baseline_rows,
            "{prop}: rows changed after rejected cycle {child}->{target}"
        );
        assert_eq!(
            rpc_ok(&sb, session, "scene.inspect", json!({}), prop),
            baseline_overview,
            "{prop}: overview changed after rejected cycle {child}->{target}"
        );
        assert_eq!(
            inspect_detail(&sb, session, prop),
            baseline_detail,
            "{prop}: detail changed after rejected cycle {child}->{target}"
        );
    }

    // Caught cycle error exposes BA_INVALID_ARGUMENT and does not roll back an
    // earlier valid edit in the same script.
    run_blood(&sb, session, CAUGHT_CYCLE_SCRIPT, false, &[], prop);
    let mut locals_caught = locals.clone();
    locals_caught[7].loc = [0.75, -1.25, 0.5];
    let caught_worlds = chain_worlds(&locals_caught);
    let caught_rows = inspect_rows(&sb, session, &names, prop);
    assert_rows_against(
        prop,
        &names,
        &caught_rows,
        &locals_caught,
        &caught_worlds,
        MAT_TOL,
    );
    let caught_frame = frame_row(&caught_rows, 1);
    for i in 0..7 {
        let row = find_object(&caught_frame["objects"], &names[i]);
        assert_row_locals(
            prop,
            &format!("{} post-caught", names[i]),
            row,
            &locals[i],
            LOCAL_TOL,
        );
        let got = row_world(prop, &names[i], row);
        let base = row_world(
            prop,
            &format!("{} baseline", names[i]),
            find_object(&frame_row(&baseline_rows, 1)["objects"], &names[i]),
        );
        near(
            prop,
            &format!("{} world unchanged by caught cycle", names[i]),
            matrix_max_diff(&got, &base),
            0.0,
            1e-6,
        );
    }
    let c7_row = find_object(&caught_frame["objects"], "C7");
    assert_row_locals(prop, "C7 post-caught", c7_row, &locals_caught[7], LOCAL_TOL);
    let c7_before = row_world(
        prop,
        "C7 baseline",
        find_object(&frame_row(&baseline_rows, 1)["objects"], "C7"),
    );
    let c7_after = row_world(prop, "C7 post-caught", c7_row);
    assert!(
        matrix_max_diff(&c7_after, &c7_before) > 1e-2,
        "{prop}: prior C7 edit must persist after caught cycle error"
    );
    let caught_overview = rpc_ok(&sb, session, "scene.inspect", json!({}), prop);
    let caught_detail = inspect_detail(&sb, session, prop);
    assert_eq!(
        parent_forest(&caught_overview),
        forest,
        "{prop}: parent forest after caught cycle"
    );
    assert_eq!(
        detail_parents(&caught_detail),
        expected_parents,
        "{prop}: parent links after caught cycle"
    );

    // Unhandled cycle failure after a valid transform edit rolls back the whole
    // program.run transaction.
    let out = run_blood_err(&sb, session, ROLLBACK_CYCLE_SCRIPT, false, &[], prop);
    expect_code(&out, "SCRIPT_ERROR", prop);
    assert_eq!(
        inspect_rows(&sb, session, &names, prop),
        caught_rows,
        "{prop}: unhandled cycle must roll back prior C7 edit (rows)"
    );
    assert_eq!(
        rpc_ok(&sb, session, "scene.inspect", json!({}), prop),
        caught_overview,
        "{prop}: unhandled cycle must roll back prior C7 edit (overview)"
    );
    assert_eq!(
        inspect_detail(&sb, session, prop),
        caught_detail,
        "{prop}: unhandled cycle must roll back prior C7 edit (detail)"
    );
}

// ---------------------------------------------------------------------------
// P-BB-06D-S03-4: depth-8 .blend save/reopen parity and post-reopen live edit
// ---------------------------------------------------------------------------

#[test]
fn t06d_s03_depth8_blend_save_reopen_parity_live_edit() {
    let prop = "P-BB-06D-S03-4";
    let sb = Sandbox::new("t06-s03-4").expect("sandbox");
    let session = "s";
    let reopen_session = "r";
    let names = names("P", 8);
    let locals = chain8_locals();
    run_blood(
        &sb,
        session,
        &chain_script("P", &locals, Some("depth8.blend")),
        true,
        &[],
        prop,
    );

    let blend = sb.path("depth8.blend");
    let info = read_blend(&blend).expect("saved .blend must parse");
    assert!(info.has_endb, "{prop}: saved .blend must contain ENDB");
    assert!(info.block_count > 0, "{prop}: saved .blend must contain blocks");

    let before_worlds = chain_worlds(&locals);
    let before_rows = inspect_rows(&sb, session, &names, prop);
    assert_rows_against(
        prop,
        &names,
        &before_rows,
        &locals,
        &before_worlds,
        MAT_TOL,
    );
    let before_overview = rpc_ok(&sb, session, "scene.inspect", json!({}), prop);
    let before_detail = inspect_detail(&sb, session, prop);
    let forest = chain_forest(&names);
    let expected_parents = expected_chain_parents(&names);
    assert_eq!(
        parent_forest(&before_overview),
        forest,
        "{prop}: initial parent forest"
    );
    assert_eq!(
        detail_parents(&before_detail),
        expected_parents,
        "{prop}: initial parent links"
    );

    let blend_path = blend.to_string_lossy().into_owned();
    let opened = rpc_ok(
        &sb,
        reopen_session,
        "session.open",
        json!({ "path": blend_path }),
        prop,
    );
    assert_eq!(
        opened["object_count"].as_i64(),
        Some(8),
        "{prop}: reopened object_count"
    );
    let mut reopened_names = scene_names(&sb, reopen_session, prop);
    reopened_names.sort();
    let mut expected_names = names.clone();
    expected_names.sort();
    assert_eq!(
        reopened_names, expected_names,
        "{prop}: reopened object names"
    );

    // Reopened hierarchy, local channels, world matrices and bounds match.
    let reopened_rows = inspect_rows(&sb, reopen_session, &names, prop);
    assert_rows_against(
        prop,
        &names,
        &reopened_rows,
        &locals,
        &before_worlds,
        MAT_TOL,
    );
    let before_frame = frame_row(&before_rows, 1);
    let reopened_frame = frame_row(&reopened_rows, 1);
    for name in &names {
        let before_row = find_object(&before_frame["objects"], name);
        let reopened_row = find_object(&reopened_frame["objects"], name);
        let before_w = row_world(prop, &format!("before {name}"), before_row);
        let reopened_w = row_world(prop, &format!("reopened {name}"), reopened_row);
        near(
            prop,
            &format!("reopened {name} matrix parity"),
            matrix_max_diff(&reopened_w, &before_w),
            0.0,
            1e-4,
        );
        assert_row_locals(
            prop,
            &format!("reopened {name}"),
            reopened_row,
            &locals[names
                .iter()
                .position(|n| n == name)
                .expect("name index")],
            LOCAL_TOL,
        );
        vec3_near(
            prop,
            &format!("reopened {name}.world_bbox.min parity"),
            json_vec3(&reopened_row["world_bbox"]["min"]),
            json_vec3(&before_row["world_bbox"]["min"]),
            1e-3,
        );
        vec3_near(
            prop,
            &format!("reopened {name}.world_bbox.max parity"),
            json_vec3(&reopened_row["world_bbox"]["max"]),
            json_vec3(&before_row["world_bbox"]["max"]),
            1e-3,
        );
    }
    let reopened_overview = rpc_ok(&sb, reopen_session, "scene.inspect", json!({}), prop);
    assert_eq!(
        parent_forest(&reopened_overview),
        forest,
        "{prop}: reopened parent forest"
    );
    let reopened_detail = inspect_detail(&sb, reopen_session, prop);
    assert_eq!(
        detail_parents(&reopened_detail),
        expected_parents,
        "{prop}: reopened parent links"
    );

    // Post-reopen edit of the root must propagate as live links, not baked
    // matrices.
    let root_edit = Trs {
        loc: [-0.8, 1.1, -0.3],
        rot: [0.15, 0.25, -0.2],
        scale: [1.25, 1.4, 0.75],
    };
    run_blood(
        &sb,
        reopen_session,
        &edit_script("P0", &root_edit),
        false,
        &[],
        prop,
    );
    let mut locals_edited = locals.clone();
    locals_edited[0] = root_edit;
    let edited_worlds = chain_worlds(&locals_edited);
    let edited_rows = inspect_rows(&sb, reopen_session, &names, prop);
    assert_rows_against(
        prop,
        &names,
        &edited_rows,
        &locals_edited,
        &edited_worlds,
        MAT_TOL,
    );
    let edited_frame = frame_row(&edited_rows, 1);
    for i in 1..8 {
        let row = find_object(&edited_frame["objects"], &names[i]);
        assert_row_locals(
            prop,
            &format!("reopened {} post-edit", names[i]),
            row,
            &locals[i],
            LOCAL_TOL,
        );
    }
    let p7_row = find_object(&edited_frame["objects"], "P7");
    let p7_after = row_world(prop, "reopened P7 post-edit", p7_row);
    assert!(
        matrix_max_diff(&p7_after, &before_worlds[7]) > 1e-2,
        "{prop}: post-reopen root edit must move P7 world matrix"
    );
    assert_eq!(
        parent_forest(&rpc_ok(&sb, reopen_session, "scene.inspect", json!({}), prop)),
        forest,
        "{prop}: reopened parent forest unchanged by live edit"
    );
    assert_eq!(
        detail_parents(&inspect_detail(&sb, reopen_session, prop)),
        expected_parents,
        "{prop}: reopened parent links unchanged by live edit"
    );
}

// ---------------------------------------------------------------------------
// P-BB-06D-S03-5: PBT for random depth-8 chain with random mid-node edit
// ---------------------------------------------------------------------------

macro_rules! pbt_trs {
    ($loc:expr, $rot:expr, $scale:expr) => {
        gens::tuple((
            gens::tuple((
                gens::f32_range($loc),
                gens::f32_range($loc),
                gens::f32_range($loc),
            )),
            gens::tuple((
                gens::f32_range($rot),
                gens::f32_range($rot),
                gens::f32_range($rot),
            )),
            gens::tuple((
                gens::f32_range($scale),
                gens::f32_range($scale),
                gens::f32_range($scale),
            )),
        ))
    };
}

#[test]
fn t06d_s03_depth8_mid_edit_propagation_pbt() {
    let prop = "P-BB-06D-S03-5";
    let sb = Sandbox::new("t06-s03-5").expect("sandbox");
    let session = "s";
    let names = names("P", 8);
    let script = pbt_depth8_script();
    let expected_parents = expected_chain_parents(&names);
    let expected_forest = chain_forest(&names);
    let generator = gens::tuple((
        gens::tuple((
            pbt_trs!(-1.5..=1.5, -1.0..=1.0, 0.5..=1.5),
            pbt_trs!(-1.5..=1.5, -1.0..=1.0, 0.5..=1.5),
            pbt_trs!(-1.5..=1.5, -1.0..=1.0, 0.5..=1.5),
            pbt_trs!(-1.5..=1.5, -1.0..=1.0, 0.5..=1.5),
            pbt_trs!(-1.5..=1.5, -1.0..=1.0, 0.5..=1.5),
            pbt_trs!(-1.5..=1.5, -1.0..=1.0, 0.5..=1.5),
            pbt_trs!(-1.5..=1.5, -1.0..=1.0, 0.5..=1.5),
            pbt_trs!(-1.5..=1.5, -1.0..=1.0, 0.5..=1.5),
        )),
        gens::u8_range(0..=7),
        pbt_trs!(-2.0..=2.0, -1.0..=1.0, 0.5..=2.0),
    ));

    bb_property(prop, 6, generator, |_cx, val| {
        let (links, mid, edit) = val;
        let (l0, l1, l2, l3, l4, l5, l6, l7) = links;
        let raw = [l0, l1, l2, l3, l4, l5, l6, l7];
        let orig: Vec<Trs> = raw.iter().map(decode_trs).collect();
        let edit_trs = decode_trs(&edit);
        let mid_idx = usize::from(mid);
        prop_assert!(mid_idx < 8, "{prop}: mid index in range");

        let fields = ["x", "y", "z", "rx", "ry", "rz", "sx", "sy", "sz"];
        let mut args: Vec<(String, String)> = Vec::new();
        for (i, trs) in orig.iter().enumerate() {
            let values = [
                trs.loc[0], trs.loc[1], trs.loc[2], trs.rot[0], trs.rot[1], trs.rot[2],
                trs.scale[0], trs.scale[1], trs.scale[2],
            ];
            for (field, value) in fields.iter().zip(values) {
                args.push(arg_f(&format!("p{i}{field}"), value));
            }
        }
        let edit_values = [
            edit_trs.loc[0],
            edit_trs.loc[1],
            edit_trs.loc[2],
            edit_trs.rot[0],
            edit_trs.rot[1],
            edit_trs.rot[2],
            edit_trs.scale[0],
            edit_trs.scale[1],
            edit_trs.scale[2],
        ];
        for (field, value) in [
            "ex", "ey", "ez", "erx", "ery", "erz", "esx", "esy", "esz",
        ]
        .iter()
        .zip(edit_values)
        {
            args.push(arg_f(field, value));
        }
        args.push(arg_u("mid", u32::from(mid)));

        run_blood(&sb, session, &script, true, &args, prop);
        let mut edited_locals = orig.clone();
        edited_locals[mid_idx] = edit_trs;
        let pre_worlds = chain_worlds(&orig);
        let worlds = chain_worlds(&edited_locals);
        let rows = inspect_rows(&sb, session, &names, prop);
        assert_rows_against(prop, &names, &rows, &edited_locals, &worlds, MAT_TOL);
        let frame = frame_row(&rows, 1);
        for i in 0..mid_idx {
            let row = find_object(&frame["objects"], &names[i]);
            let got = row_world(prop, &names[i], row);
            prop_assert!(
                matrix_max_diff(&got, &pre_worlds[i]) <= MAT_TOL,
                "{prop}: ancestor {} world must stay at pre-edit value",
                names[i]
            );
        }
        let mid_row = find_object(&frame["objects"], &names[mid_idx]);
        assert_row_locals(
            prop,
            &format!("P{mid_idx} edited"),
            mid_row,
            &edit_trs,
            LOCAL_TOL,
        );
        for i in 0..8 {
            if i != mid_idx {
                let row = find_object(&frame["objects"], &names[i]);
                assert_row_locals(
                    prop,
                    &format!("{} untouched", names[i]),
                    row,
                    &orig[i],
                    LOCAL_TOL,
                );
            }
        }
        let overview = rpc_ok(&sb, session, "scene.inspect", json!({}), prop);
        prop_assert_eq!(
            parent_forest(&overview),
            expected_forest.clone(),
            "{prop}: parent forest after edit"
        );
        let detail = inspect_detail(&sb, session, prop);
        prop_assert_eq!(
            detail_parents(&detail),
            expected_parents.clone(),
            "{prop}: parent links after edit"
        );
    })
    .check();
}
